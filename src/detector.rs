//! Letterbox → rten inference → decoding. The geometry, thresholds and
//! rounding follow the Go version so both return the same detections.
use crate::labels::LABELS;
use image::{DynamicImage, Rgb, RgbImage};
use rten::{Model, NodeId, RunOptions, ThreadPool};
use rten_tensor::Layout as _;
use rten_tensor::Tensor;
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const IOU_THRESHOLD: f32 = 0.45;
const MAX_DETECTIONS: usize = 300;
/// Minimum score for raw layouts: bounds the cost of NMS.
const DECODE_FLOOR: f32 = 0.01;
const PAD: u8 = 114;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Layout {
    /// `[1, N, 6]`: x1, y1, x2, y2, score, class (NMS-free export).
    E2e,
    /// `[1, 4+classes, anchors]`.
    Raw,
    /// `[1, anchors, 4+classes]`.
    RawTransposed,
}

impl Layout {
    pub fn name(self) -> &'static str {
        match self {
            Layout::E2e => "e2e",
            Layout::Raw => "raw+nms",
            Layout::RawTransposed => "raw-transposed+nms",
        }
    }

    fn from_shape(shape: &[usize], img_size: usize) -> Result<Layout, String> {
        let anchors: usize = [8, 16, 32].iter().map(|s| (img_size / s).pow(2)).sum();
        let classes = 5..=260;
        let many = 100..=200_000;
        match *shape {
            // A 2-class transposed export is also [1, A, 6]: the anchor count
            // implied by the input size tells it apart from an e2e export.
            [1, n, 6] if n != 6 && n == anchors => Ok(Layout::RawTransposed),
            [1, n, 6] if n != 6 && (1..=4096).contains(&n) => Ok(Layout::E2e),
            [1, c, a] if classes.contains(&c) && many.contains(&a) => Ok(Layout::Raw),
            [1, a, c] if c != 6 && classes.contains(&c) && many.contains(&a) => {
                Ok(Layout::RawTransposed)
            }
            _ => Err(format!(
                "unexpected output shape {shape:?} (want [1,N,6] or [1,4+nc,A])"
            )),
        }
    }
}

/// Coordinates are x_min, y_min, x_max, y_max.
#[derive(Debug)]
pub struct Detection {
    pub class_id: usize,
    pub confidence: f64,
    pub bbox: [f64; 4],
    pub norm: [f64; 4],
}

/// A letterboxed image, with what is needed to map boxes back.
pub struct Input {
    data: Vec<f32>,
    scale: f64,
    pad: (usize, usize),
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Candidate {
    bbox: [f32; 4],
    score: f32,
    class: usize,
}

pub struct Detector {
    model: Model,
    input: NodeId,
    output: NodeId,
    options: RunOptions,
    img_size: usize,
    pub layout: Layout,
}

impl Detector {
    /// Loads the model and learns its output layout with an all-zero inference.
    pub fn load(path: &Path, img_size: usize, threads: usize) -> Result<Detector, String> {
        let model = Model::load_file(path).map_err(|e| format!("load model {path:?}: {e}"))?;
        let (Some(&input), Some(&output)) = (model.input_ids().first(), model.output_ids().first())
        else {
            return Err("model has no inputs/outputs".into());
        };
        let mut options = RunOptions::default();
        options.thread_pool = Some(Arc::new(ThreadPool::with_num_threads(threads)));
        let mut det = Detector {
            model,
            input,
            output,
            options,
            img_size,
            layout: Layout::Raw,
        };
        let out = det
            .run(vec![0.0; 3 * img_size * img_size])
            .map_err(|e| format!("{e} (is IMG_SIZE={img_size} matching the export?)"))?;
        det.layout = Layout::from_shape(out.shape(), img_size)?;
        Ok(det)
    }

    fn run(&self, data: Vec<f32>) -> Result<Tensor<f32>, String> {
        let input = Tensor::from_data(&[1, 3, self.img_size, self.img_size], data);
        let mut out = self
            .model
            .run(
                vec![(self.input, input.into())],
                &[self.output],
                Some(self.options.clone()),
            )
            .map_err(|e| format!("inference: {e}"))?;
        out.remove(0)
            .try_into()
            .map_err(|e| format!("output data: {e:?}"))
    }

    pub fn preprocess(&self, img: DynamicImage) -> Input {
        letterbox(&flatten(img), self.img_size)
    }

    /// Returns the detections, best first, and the inference time in ms.
    pub fn detect(
        &self,
        mut input: Input,
        min_conf: f32,
        classes: &HashSet<usize>,
    ) -> Result<(Vec<Detection>, f64), String> {
        let data = std::mem::take(&mut input.data);
        let start = Instant::now();
        let out = self.run(data)?;
        let ms = start.elapsed().as_micros() as f64 / 1000.0;

        let (d1, d2) = (out.size(1), out.size(2));
        let flat = out.into_data();
        let candidates = match self.layout {
            Layout::E2e => decode_e2e(&flat, min_conf, classes),
            Layout::Raw => decode_raw(|c, a| flat[c * d2 + a], d1 - 4, d2, min_conf, classes),
            Layout::RawTransposed => {
                decode_raw(|c, a| flat[a * d2 + c], d2 - 4, d1, min_conf, classes)
            }
        };
        let mut dets: Vec<_> = candidates
            .iter()
            .filter_map(|c| to_detection(c, &input))
            .collect();
        dets.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
        dets.truncate(MAX_DETECTIONS);
        Ok((dets, ms))
    }
}

/// Converts to RGB, blending any transparency over the padding colour.
fn flatten(img: DynamicImage) -> RgbImage {
    if !img.color().has_alpha() {
        return img.into_rgb8();
    }
    let rgba = img.into_rgba8();
    RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let [r, g, b, a] = rgba.get_pixel(x, y).0;
        let blend = |v: u8| ((v as u32 * a as u32 + PAD as u32 * (255 - a as u32)) / 255) as u8;
        Rgb([blend(r), blend(g), blend(b)])
    })
}

/// Source indices and weight of the second one, for each output position.
fn sample_points(src: usize, dst: usize) -> Vec<(usize, usize, f32)> {
    let step = src as f64 / dst as f64;
    (0..dst)
        .map(|i| {
            let pos = ((i as f64 + 0.5) * step - 0.5).clamp(0.0, (src - 1) as f64);
            let lo = pos as usize;
            (lo, (lo + 1).min(src - 1), (pos - lo as f64) as f32)
        })
        .collect()
}

/// Resizes into a size×size NCHW tensor (0..1), keeping the aspect ratio and
/// centring on gray. Uses the 4 nearest pixels, like OpenCV's INTER_LINEAR.
fn letterbox(img: &RgbImage, size: usize) -> Input {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let scale = (size as f64 / w as f64).min(size as f64 / h as f64);
    let fit = |v: usize| ((v as f64 * scale + 0.5) as usize).clamp(1, size);
    let (nw, nh) = (fit(w), fit(h));
    let pad = ((size - nw) / 2, (size - nh) / 2);

    let plane = size * size;
    let mut data = vec![PAD as f32 / 255.0; 3 * plane];
    let pixels = img.as_raw();
    let columns = sample_points(w, nw);
    for (y, (y0, y1, fy)) in sample_points(h, nh).into_iter().enumerate() {
        let (top, bottom) = (
            &pixels[y0 * w * 3..][..w * 3],
            &pixels[y1 * w * 3..][..w * 3],
        );
        let row = (y + pad.1) * size + pad.0;
        for (x, &(x0, x1, fx)) in columns.iter().enumerate() {
            for c in 0..3 {
                let lerp = |line: &[u8]| {
                    line[x0 * 3 + c] as f32 * (1.0 - fx) + line[x1 * 3 + c] as f32 * fx
                };
                let v = lerp(top) * (1.0 - fy) + lerp(bottom) * fy;
                // Same 16-bit → 8-bit truncation as Go's image/draw.
                data[c * plane + row + x] = ((v * 257.0) as u32 >> 8) as f32 / 255.0;
            }
        }
    }
    Input {
        data,
        scale,
        pad,
        width: img.width(),
        height: img.height(),
    }
}

fn wanted(classes: &HashSet<usize>, class: usize) -> bool {
    classes.is_empty() || classes.contains(&class)
}

fn decode_e2e(flat: &[f32], min_conf: f32, classes: &HashSet<usize>) -> Vec<Candidate> {
    flat.as_chunks::<6>()
        .0
        .iter()
        .filter(|r| r.iter().all(|v| v.is_finite()) && r[4] >= min_conf && r[5] >= 0.0)
        .map(|r| Candidate {
            bbox: [r[0], r[1], r[2], r[3]],
            score: r[4],
            class: r[5] as usize,
        })
        .filter(|c| wanted(classes, c.class))
        .collect()
}

/// Decodes `at(row, anchor)` (rows: cx, cy, w, h, then one score per class)
/// with greedy per-class NMS.
fn decode_raw(
    at: impl Fn(usize, usize) -> f32,
    num_classes: usize,
    anchors: usize,
    min_conf: f32,
    classes: &HashSet<usize>,
) -> Vec<Candidate> {
    let floor = min_conf.max(DECODE_FLOOR);
    // Keep the best class of each anchor, reading row by row.
    let mut best = vec![(0.0f32, 0usize); anchors];
    for class in 0..num_classes {
        for (a, b) in best.iter_mut().enumerate() {
            let score = at(4 + class, a);
            if score > b.0 {
                *b = (score, class);
            }
        }
    }
    let mut found: Vec<Candidate> = best
        .into_iter()
        .enumerate()
        .filter(|(_, (score, class))| {
            score.is_finite() && *score >= floor && wanted(classes, *class)
        })
        .map(|(a, (score, class))| {
            let (cx, cy, hw, hh) = (at(0, a), at(1, a), at(2, a) / 2.0, at(3, a) / 2.0);
            Candidate {
                bbox: [cx - hw, cy - hh, cx + hw, cy + hh],
                score,
                class,
            }
        })
        .filter(|c| c.bbox.iter().all(|v| v.is_finite()))
        .collect();
    found.sort_by(|a, b| b.score.total_cmp(&a.score));

    let mut kept: Vec<Candidate> = Vec::new();
    for c in found {
        if !kept
            .iter()
            .any(|k| k.class == c.class && iou(&k.bbox, &c.bbox) > IOU_THRESHOLD)
        {
            kept.push(c);
        }
    }
    kept
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let w = a[2].min(b[2]) - a[0].max(b[0]);
    let h = a[3].min(b[3]) - a[1].max(b[1]);
    if w <= 0.0 || h <= 0.0 {
        return 0.0;
    }
    let area = |r: &[f32; 4]| (r[2] - r[0]) * (r[3] - r[1]);
    let union = area(a) + area(b) - w * h;
    if union <= 0.0 { 0.0 } else { w * h / union }
}

fn round(v: f64, digits: i32) -> f64 {
    let p = 10f64.powi(digits);
    (v * p).round() / p
}

/// Maps a candidate to original-image pixels; None if unlabelled or degenerate.
fn to_detection(c: &Candidate, input: &Input) -> Option<Detection> {
    if c.class >= LABELS.len() {
        return None;
    }
    let (w, h) = (input.width as f64, input.height as f64);
    let map = |v: f32, pad: usize, max: f64| {
        round(((v as f64 - pad as f64) / input.scale).clamp(0.0, max), 2)
    };
    let (px, py) = input.pad;
    let [x1, y1, x2, y2] = c.bbox;
    let bbox = [
        map(x1, px, w),
        map(y1, py, h),
        map(x2, px, w),
        map(y2, py, h),
    ];
    if bbox[2] <= bbox[0] || bbox[3] <= bbox[1] {
        return None;
    }
    Some(Detection {
        class_id: c.class,
        confidence: round((c.score as f64).min(1.0), 4),
        bbox,
        norm: [
            round(bbox[0] / w, 6),
            round(bbox[1] / h, 6),
            round(bbox[2] / w, 6),
            round(bbox[3] / h, 6),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts() {
        let of = |s: &[usize], size| Layout::from_shape(s, size);
        assert_eq!(of(&[1, 84, 8400], 640), Ok(Layout::Raw));
        assert_eq!(of(&[1, 8400, 84], 640), Ok(Layout::RawTransposed));
        assert_eq!(of(&[1, 300, 6], 640), Ok(Layout::E2e));
        assert_eq!(of(&[1, 8400, 6], 640), Ok(Layout::RawTransposed));
        assert_eq!(of(&[1, 6, 8400], 640), Ok(Layout::Raw));
        assert!(of(&[1, 5000, 6], 640).is_err());
        assert!(of(&[2, 84, 8400], 640).is_err());
        assert!(of(&[1, 84], 640).is_err());
    }

    #[test]
    fn letterbox_geometry_and_padding() {
        let input = letterbox(&RgbImage::from_pixel(810, 1080, Rgb([255, 0, 0])), 640);
        assert_eq!(input.pad, (80, 0));
        assert!((input.scale - 640.0 / 1080.0).abs() < 1e-9);
        let gray = PAD as f32 / 255.0;
        assert_eq!((input.data[79], input.data[80]), (gray, 1.0));
        assert_eq!((input.data[559], input.data[560]), (1.0, gray));
        assert_eq!(input.data[640 * 640 + 80], 0.0);
        // Extreme ratios and 1-pixel images must not panic.
        letterbox(&RgbImage::new(4096, 1), 640);
        letterbox(&RgbImage::new(1, 1), 640);
    }

    #[test]
    fn transparency_becomes_padding_gray() {
        let img = DynamicImage::ImageRgba8(image::RgbaImage::new(2, 2));
        assert_eq!(flatten(img).get_pixel(0, 0).0, [PAD; 3]);
    }

    #[test]
    fn raw_nms_both_orientations() {
        // Anchors: two overlapping class 0, one overlapping class 1, one weak.
        let rows = [
            [50.0, 51.0, 50.0, 200.0],
            [50.0, 50.0, 50.0, 200.0],
            [20.0, 20.0, 20.0, 20.0],
            [20.0, 20.0, 20.0, 20.0],
            [0.9, 0.8, 0.0, 0.1],
            [0.1, 0.1, 0.7, 0.0f32],
        ];
        let all = HashSet::new();
        let got = decode_raw(|r, a| rows[r][a], 2, 4, 0.25, &all);
        let summary: Vec<_> = got.iter().map(|c| (c.class, c.score)).collect();
        assert_eq!(summary, [(0, 0.9), (1, 0.7)]);
        assert_eq!(got[0].bbox, [40.0, 40.0, 60.0, 60.0]);
        assert_eq!(
            decode_raw(|r, a| rows[r][a], 2, 4, 0.25, &HashSet::from([1])).len(),
            1
        );
    }

    #[test]
    fn e2e_filters_bad_rows() {
        let flat = [
            [1.0, 1.0, 9.0, 9.0, 0.9, 2.0],
            [1.0, 1.0, 9.0, 9.0, 0.1, 2.0],
            [1.0, 1.0, 9.0, 9.0, f32::NAN, 2.0],
            [f32::INFINITY, 1.0, 9.0, 9.0, 0.9, 2.0],
            [1.0, 1.0, 9.0, 9.0, 0.9, -1.0],
        ]
        .concat();
        assert_eq!(decode_e2e(&flat, 0.25, &HashSet::new()).len(), 1);
        assert_eq!(decode_e2e(&flat, 0.25, &HashSet::from([3])).len(), 0);
    }
}
