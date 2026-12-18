use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use clap::{Parser, ValueEnum};
use eyre::{Context, ContextCompat, Result, bail, ensure};
use image::{DynamicImage, GrayImage, ImageFormat};
use sam3rs::{Embedding, PointPrompt, Precision, RgbImage, Sam3};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum PrecisionChoice {
    Fp32,
    Bf16,
}

impl From<PrecisionChoice> for Precision {
    fn from(value: PrecisionChoice) -> Self {
        match value {
            PrecisionChoice::Fp32 => Self::Fp32,
            PrecisionChoice::Bf16 => Self::Bf16,
        }
    }
}

#[derive(Debug, Parser)]
#[command(about = "Native SAM 3 point-prompt segmentation; writes one 8-bit mask PNG")]
struct Args {
    /// Local directory containing model.safetensors, vocab.json, and merges.txt.
    #[arg(long = "model", alias = "model-dir")]
    model: PathBuf,

    /// Input PNG/JPEG image. Coordinates refer to its decoded pixels, origin top-left.
    #[arg(long, required_unless_present = "worker", conflicts_with = "worker")]
    image: Option<PathBuf>,

    /// Point as +x,y (foreground) or -x,y (background). Repeat to refine the mask.
    #[arg(long = "point", action = clap::ArgAction::Append, allow_hyphen_values = true, conflicts_with = "worker")]
    points: Vec<String>,

    /// Destination for an 8-bit grayscale PNG (0 outside, 255 inside).
    #[arg(long, required_unless_present = "worker", conflicts_with = "worker")]
    output: Option<PathBuf>,

    /// Read requests from stdin and reuse the most recent image embedding.
    #[arg(long)]
    worker: bool,

    /// SAM numeric mode. fp32 is the reference mode; bf16 uses BF16 in the vision trunk.
    #[arg(long, value_enum, default_value_t = PrecisionChoice::Fp32)]
    precision: PrecisionChoice,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if !args.worker {
        ensure!(
            !args.points.is_empty(),
            "at least one --point +x,y or --point -x,y is required"
        );
    }

    let loaded = Instant::now();
    let model = Sam3::load(&args.model, 0, args.precision.into()).wrap_err_with(|| {
        format!(
            "loading SAM 3 bundle {} (requires Apple silicon and macOS 26.1+)",
            args.model.display()
        )
    })?;
    let load_time = loaded.elapsed();

    if args.worker {
        return run_worker(&model, micros(load_time));
    }

    let image = args.image.as_deref().wrap_err("missing image")?;
    let output = args.output.as_deref().wrap_err("missing output")?;

    let image_started = Instant::now();
    let rgb = open_rgb_composited(image)?;
    let points = args
        .points
        .iter()
        .map(|raw| parse_point(raw, rgb.width(), rgb.height()))
        .collect::<Result<Vec<_>>>()?;
    let embedding = model.encode(&rgb).wrap_err("encoding input image")?;
    let encoded_time = image_started.elapsed();

    let inference_started = Instant::now();
    let result = model
        .segment_points(&embedding, &points)
        .wrap_err("decoding point prompts")?;
    let inference_time = inference_started.elapsed();
    write_mask(&result.mask, rgb.width(), rgb.height(), output, false)?;

    eprintln!(
        "mask={}x{} score={:.4} precision={} load={:.2?} encode={:.2?} decode={:.2?}",
        rgb.width(),
        rgb.height(),
        result.score,
        model.precision(),
        load_time,
        encoded_time,
        inference_time
    );
    Ok(())
}

fn write_mask(
    pixels: &[u8],
    width: usize,
    height: usize,
    output: &Path,
    unique: bool,
) -> Result<()> {
    ensure!(
        pixels.len() == width * height,
        "SAM 3 returned {} mask pixels for a {}x{} image",
        pixels.len(),
        width,
        height
    );

    let mask_pixels = pixels
        .iter()
        .map(|&pixel| if pixel == 0 { 0 } else { 255 })
        .collect();
    let mask = GrayImage::from_raw(width as u32, height as u32, mask_pixels)
        .wrap_err("building full-resolution output mask")?;
    if let Some(parent) = output.parent().filter(|path| !path.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .wrap_err_with(|| format!("creating output directory {}", parent.display()))?;
    }
    let mask = DynamicImage::ImageLuma8(mask);
    if unique {
        // Never overwrite an earlier result. Remove a partial file on write failure.
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(output)
            .wrap_err_with(|| format!("creating unique mask {}", output.display()))?;
        let written = (|| -> Result<()> {
            let mut writer = std::io::BufWriter::new(file);
            mask.write_to(&mut writer, ImageFormat::Png)?;
            writer.flush()?;
            Ok(())
        })();
        if written.is_err() {
            let _ = std::fs::remove_file(output);
        }
        written.wrap_err_with(|| format!("writing mask {}", output.display()))?;
    } else {
        mask.save_with_format(output, ImageFormat::Png)
            .wrap_err_with(|| format!("writing mask {}", output.display()))?;
    }
    Ok(())
}

#[derive(Deserialize)]
struct Request {
    id: String,
    image: PathBuf,
    output: PathBuf,
    points: Vec<String>,
}

struct CachedImage {
    path: PathBuf,
    embedding: Embedding,
}

#[derive(Serialize)]
struct Response<'a> {
    id: &'a str,
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    hit: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    load_us: Option<u128>,
    #[serde(skip_serializing_if = "Option::is_none")]
    encode_us: Option<u128>,
    #[serde(skip_serializing_if = "Option::is_none")]
    decode_us: Option<u128>,
}

fn micros(duration: Duration) -> u128 {
    duration.as_micros()
}

fn run_worker(model: &Sam3, load_us: u128) -> Result<()> {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut cache = None;
    let mut load_us = load_us;
    for line in stdin.lock().lines() {
        let line = line.wrap_err("reading worker request")?;
        // Recover the id when the rest of a request is malformed.
        let value: serde_json::Value = serde_json::from_str(&line).unwrap_or_default();
        let id = value
            .get("id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_owned();
        let result = serde_json::from_value::<Request>(value)
            .map_err(eyre::Report::from)
            .and_then(|request| process_request(model, &mut cache, &request));
        let response = match result {
            Ok((hit, encode_us, decode_us)) => {
                eprintln!(
                    "sam3 worker hit={hit} load_us={load_us} encode_us={encode_us} decode_us={decode_us}"
                );
                Response {
                    id: &id,
                    ok: true,
                    hit: Some(hit),
                    load_us: Some(load_us),
                    encode_us: Some(encode_us),
                    decode_us: Some(decode_us),
                }
            }
            Err(error) => {
                eprintln!("sam3 worker request failed: {error:#}");
                Response {
                    id: &id,
                    ok: false,
                    hit: None,
                    load_us: None,
                    encode_us: None,
                    decode_us: None,
                }
            }
        };
        serde_json::to_writer(&mut out, &response)?;
        writeln!(out)?;
        out.flush()?;
        load_us = 0;
    }
    Ok(())
}

fn process_request(
    model: &Sam3,
    cache: &mut Option<CachedImage>,
    request: &Request,
) -> Result<(bool, u128, u128)> {
    ensure!(!request.id.is_empty(), "request id must not be empty");
    ensure!(request.image.is_absolute(), "image path must be absolute");
    ensure!(!request.points.is_empty(), "at least one point is required");
    let hit = cache
        .as_ref()
        .is_some_and(|entry| entry.path == request.image);
    let mut encode_us = 0;
    if !hit {
        // Release the previous GPU embedding before starting another encode.
        *cache = None;
        let started = Instant::now();
        let rgb = open_rgb_composited(&request.image)?;
        for raw in &request.points {
            parse_point(raw, rgb.width(), rgb.height())?;
        }
        let embedding = model.encode(&rgb).wrap_err("encoding input image")?;
        encode_us = micros(started.elapsed());
        *cache = Some(CachedImage {
            path: request.image.clone(),
            embedding,
        });
    }
    let embedding = &cache
        .as_ref()
        .wrap_err("missing cached embedding")?
        .embedding;
    let points = request
        .points
        .iter()
        .map(|raw| parse_point(raw, embedding.width(), embedding.height()))
        .collect::<Result<Vec<_>>>()?;
    let started = Instant::now();
    let result = model
        .segment_points(embedding, &points)
        .wrap_err("decoding point prompts")?;
    let decode_us = micros(started.elapsed());
    write_mask(
        &result.mask,
        embedding.width(),
        embedding.height(),
        &request.output,
        true,
    )?;
    Ok((hit, encode_us, decode_us))
}

fn open_rgb_composited(path: &std::path::Path) -> Result<RgbImage> {
    let decoded =
        image::open(path).wrap_err_with(|| format!("opening image {}", path.display()))?;
    let rgba = decoded.to_rgba8();
    let (width, height) = rgba.dimensions();
    let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);

    // Transparent pixels have no visible color. Composite them onto neutral gray so hidden
    // RGB values do not influence segmentation while fully opaque input remains unchanged.
    const BACKGROUND: u16 = 127;
    for pixel in rgba.pixels() {
        let [red, green, blue, alpha] = pixel.0;
        let alpha = u16::from(alpha);
        let composite = |channel: u8| -> u8 {
            ((u16::from(channel) * alpha + BACKGROUND * (255 - alpha) + 127) / 255) as u8
        };
        rgb.extend_from_slice(&[composite(red), composite(green), composite(blue)]);
    }

    RgbImage::new(width as usize, height as usize, rgb).wrap_err("building SAM RGB image")
}

fn parse_point(raw: &str, width: usize, height: usize) -> Result<PointPrompt> {
    let (positive, body) = match raw.as_bytes().first() {
        Some(b'+') => (true, &raw[1..]),
        Some(b'-') => (false, &raw[1..]),
        _ => bail!("point {raw:?} must start with + or -"),
    };
    let (x, y) = body
        .split_once(',')
        .wrap_err_with(|| format!("point {raw:?} must be signed x,y"))?;
    if y.contains(',') {
        bail!("point {raw:?} must contain exactly two coordinates");
    }
    let x = x
        .parse::<f32>()
        .wrap_err_with(|| format!("invalid x coordinate in {raw:?}"))?;
    let y = y
        .parse::<f32>()
        .wrap_err_with(|| format!("invalid y coordinate in {raw:?}"))?;
    if !x.is_finite()
        || !y.is_finite()
        || x < 0.0
        || y < 0.0
        || x >= width as f32
        || y >= height as f32
    {
        bail!("point {raw:?} lies outside the {width}x{height} input image");
    }
    PointPrompt::new(x, y, positive).wrap_err_with(|| format!("invalid point {raw:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_and_one_shot_arguments_are_exclusive() {
        assert!(Args::try_parse_from(["sam3-click", "--model", "/model", "--worker"]).is_ok());
        assert!(
            Args::try_parse_from([
                "sam3-click",
                "--model",
                "/model",
                "--worker",
                "--image",
                "/image"
            ])
            .is_err()
        );
        assert!(Args::try_parse_from(["sam3-click", "--model", "/model"]).is_err());
    }

    #[test]
    fn unique_mask_matches_one_shot_and_rejects_overwrite() -> Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "cogni-sam3-mask-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        std::fs::create_dir(&dir)?;
        let result = (|| -> Result<()> {
            let normal = dir.join("normal.png");
            let unique = dir.join("unique.png");
            let pixels = [0, 1, 1, 0];
            write_mask(&pixels, 2, 2, &normal, false)?;
            write_mask(&pixels, 2, 2, &unique, true)?;
            let bytes = std::fs::read(&normal)?;
            assert_eq!(bytes, std::fs::read(&unique)?);
            assert!(write_mask(&[1, 1, 1, 1], 2, 2, &unique, true).is_err());
            assert_eq!(bytes, std::fs::read(&unique)?);
            Ok(())
        })();
        let _ = std::fs::remove_dir_all(dir);
        result
    }
}
