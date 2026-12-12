use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, ValueEnum};
use eyre::{Context, ContextCompat, Result, bail, ensure};
use image::{DynamicImage, GrayImage, ImageFormat};
use sam3rs::{PointPrompt, Precision, RgbImage, Sam3};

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
    #[arg(long)]
    image: PathBuf,

    /// Point as +x,y (foreground) or -x,y (background). Repeat to refine the mask.
    #[arg(long = "point", action = clap::ArgAction::Append, allow_hyphen_values = true)]
    points: Vec<String>,

    /// Destination for an 8-bit grayscale PNG (0 outside, 255 inside).
    #[arg(long)]
    output: PathBuf,

    /// SAM numeric mode. fp32 is the reference mode; bf16 uses BF16 in the vision trunk.
    #[arg(long, value_enum, default_value_t = PrecisionChoice::Fp32)]
    precision: PrecisionChoice,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        !args.points.is_empty(),
        "at least one --point +x,y or --point -x,y is required"
    );

    let loaded = Instant::now();
    let model = Sam3::load(&args.model, 0, args.precision.into()).wrap_err_with(|| {
        format!(
            "loading SAM 3 bundle {} (requires Apple silicon and macOS 26.1+)",
            args.model.display()
        )
    })?;
    let load_time = loaded.elapsed();

    let image_started = Instant::now();
    let rgb = open_rgb_composited(&args.image)?;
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
    ensure!(
        result.mask.len() == rgb.width() * rgb.height(),
        "SAM 3 returned {} mask pixels for a {}x{} image",
        result.mask.len(),
        rgb.width(),
        rgb.height()
    );

    let mask_pixels = result
        .mask
        .iter()
        .map(|&pixel| if pixel == 0 { 0 } else { 255 })
        .collect();
    let mask = GrayImage::from_raw(rgb.width() as u32, rgb.height() as u32, mask_pixels)
        .wrap_err("building full-resolution output mask")?;
    if let Some(parent) = args
        .output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)
            .wrap_err_with(|| format!("creating output directory {}", parent.display()))?;
    }
    DynamicImage::ImageLuma8(mask)
        .save_with_format(&args.output, ImageFormat::Png)
        .wrap_err_with(|| format!("writing mask {}", args.output.display()))?;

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
