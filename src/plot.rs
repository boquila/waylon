//! Standalone spectrograms with predictions in source coordinates.

use crate::{AudioInfo, AudioSource, Classification, Detection, Prediction, Result, Segment};
use anyhow::ensure;
use std::fmt::Write;

mod spectrum;

const LEFT: f64 = 86.0;
const TOP: f64 = 86.0;
const WIDTH: f64 = 900.0;
const HEIGHT: f64 = 340.0;
const MAX_EVENTS: usize = 48;

/// Render a self-contained SVG from the source and both outputs of
/// [`Predictor::inference_with_info`](crate::Predictor::inference_with_info).
/// Streams the original recording again. The linear-frequency spectrogram
/// shows the loudest signal in each cell over a 60 dB range. The preview
/// includes up to 48 events or the three highest per-class peak scores.
pub fn plot_svg<'a>(
    source: impl Into<AudioSource<'a>>,
    info: AudioInfo,
    prediction: &Prediction,
) -> Result<String> {
    let caption = match prediction {
        Prediction::Classifications(items) => summary("class", items)?,
        Prediction::Tags(items) => summary("tag", items)?,
        Prediction::Detections(events) => event_count(events.len(), "detection"),
        Prediction::Segments(events) => event_count(events.len(), "segment"),
        Prediction::Embeddings(e) => {
            return plot_embedding_svg(source, info, e.audio_embedding.len(), e.windows.len());
        }
    };
    render(
        source.into(),
        info,
        &caption,
        prediction.detections(),
        prediction.segments(),
    )
}

fn event_count(count: usize, kind: &str) -> String {
    match count {
        1 => format!("1 {kind}"),
        count if count > MAX_EVENTS => format!("Top {MAX_EVENTS} of {count} {kind}s"),
        count => format!("{count} {kind}s"),
    }
}

/// Render a spectrogram after visiting embeddings without retaining the windows.
pub fn plot_embedding_svg<'a>(
    source: impl Into<AudioSource<'a>>,
    info: AudioInfo,
    dimension: usize,
    windows: usize,
) -> Result<String> {
    let plural = if windows == 1 { "" } else { "s" };
    let caption = format!("{dimension}-dimensional embedding   ·   {windows} window{plural}");
    render(source.into(), info, &caption, None, None)
}

fn render(
    source: AudioSource<'_>,
    info: AudioInfo,
    caption: &str,
    events: Option<&[Detection]>,
    segments: Option<&[Segment]>,
) -> Result<String> {
    ensure!(
        info.source_rate > 0 && info.source_samples > 0,
        "missing source audio information"
    );
    let name = match &source {
        AudioSource::Path(path) => path.file_name().unwrap_or_default().to_string_lossy(),
        _ => "Recording".into(),
    };
    let title = xml(&short(&name, 40));
    let image = spectrum::heatmap(source, info)?;
    let duration = info.duration();
    let (timeline, extra) = segment_bars(segments.unwrap_or_default(), duration)?;
    let height = 500 + extra;
    let time_y = 483 + extra;
    let nyquist = f64::from(info.source_rate) / 2.0;
    let (time, unit) = if duration < 0.001 {
        (duration * 1e6, "µs")
    } else if duration < 1.0 {
        (duration * 1e3, "ms")
    } else {
        (duration, "s")
    };
    let (freq, hz) = if nyquist >= 1000.0 {
        (nyquist / 1000.0, "kHz")
    } else {
        (nyquist, "Hz")
    };
    let meta = format!(
        "{} {hz}   ·   {} {unit}",
        decimal(freq * 2.0),
        decimal(time)
    );
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" role="img" aria-labelledby="title description" width="1080" height="{height}" viewBox="0 0 1080 {height}" font-family="Inter, Segoe UI, DejaVu Sans, sans-serif" font-size="16" fill="#26354e">
<title id="title">{title} — {caption}</title>
<desc id="description">Spectrogram at {meta}. Frequency increases upwards. Power is relative to the recording peak.</desc>
<rect width="1080" height="{height}" fill="#fafbfd"/>
<text x="{LEFT}" y="40" font-weight="700" font-size="26" fill="#111e36">{title}</text>
<text x="{LEFT}" y="68" font-size="17">{caption}</text>
<text x="986" y="40" text-anchor="end" font-size="17">{meta}</text>
<image x="{LEFT}" y="{TOP}" width="{WIDTH}" height="{HEIGHT}" preserveAspectRatio="none" xlink:href="data:image/png;base64,{image}"/>
<text transform="translate(24 256) rotate(-90)" text-anchor="middle" font-weight="600" font-size="18">Frequency ({hz})</text>
<text x="536" y="{time_y}" text-anchor="middle" font-weight="600" font-size="18">Time ({unit})</text>
"##
    );
    for (position, label) in ticks(time, 8.0) {
        let x = LEFT + WIDTH * position;
        writeln!(
            svg,
            r##"<path d="M{x:.2} 86v340" stroke="#fff" opacity=".14"/><text x="{x:.2}" y="451" text-anchor="middle">{label}</text>"##
        )?;
    }
    for (position, label) in ticks(freq, 6.0) {
        let y = TOP + HEIGHT * (1.0 - position);
        writeln!(
            svg,
            r##"<path d="M86 {y:.2}h900" stroke="#fff" opacity=".14"/><text x="73" y="{:.2}" text-anchor="end">{label}</text>"##,
            y + 5.5
        )?;
    }
    svg.push_str(r#"<defs><linearGradient id="scale" x1="0" x2="0" y1="1" y2="0">"#);
    for (i, [r, g, b]) in spectrum::COLORS.into_iter().enumerate() {
        write!(
            svg,
            r##"<stop offset="{:.4}" stop-color="#{r:02x}{g:02x}{b:02x}"/>"##,
            i as f64 / 6.0
        )?;
    }
    svg.push_str(
        r#"</linearGradient></defs>
<text x="1016" y="68" text-anchor="middle" font-weight="600">dB</text>
<rect x="1008" y="86" width="16" height="340" fill="url(#scale)"/>
"#,
    );
    for i in 0..=6 {
        let y = TOP + i as f64 / 6.0 * HEIGHT + 5.5;
        writeln!(svg, r#"<text x="1032" y="{y:.2}">{}</text>"#, i * -10)?;
    }
    if let Some(events) = events {
        annotate(&mut svg, events, duration, nyquist)?;
    }
    svg.push_str(&timeline);
    svg.push_str("</svg>\n");
    Ok(svg)
}

fn decimal(value: f64) -> String {
    format!("{value:.3}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_owned()
}

fn ticks(range: f64, target: f64) -> impl Iterator<Item = (f64, String)> {
    let desired = range / target;
    let scale = 10_f64.powf(desired.log10().floor());
    let step = [1.0, 2.0, 5.0, 10.0]
        .into_iter()
        .map(|n| n * scale)
        .find(|s| *s >= desired)
        .unwrap_or(10.0 * scale);
    (0..=(range / step + 1e-8) as usize).map(move |i| {
        let value = step * i as f64;
        (value / range, decimal(value))
    })
}

// Leave space for wide glyphs without relying on fonts installed on the host.
fn short(text: &str, mut room: usize) -> String {
    let mut value = String::new();
    for c in text.chars() {
        let width = if c.is_ascii() { 1 } else { 2 };
        if room < width {
            value.push('…');
            break;
        }
        room -= width;
        value.push(c);
    }
    value
}

fn xml(text: &str) -> String {
    text.replace(
        |c: char| c.is_control() || matches!(c, '\u{fffe}' | '\u{ffff}'),
        " ",
    )
    .replace('&', "&amp;")
    .replace('<', "&lt;")
    .replace('>', "&gt;")
    .replace('"', "&quot;")
    .replace('\'', "&apos;")
}

fn summary(kind: &str, items: &[Classification]) -> Result<String> {
    let mut top: Vec<&Classification> = Vec::new();
    for item in items {
        ensure!(
            (0.0..=1.0).contains(&item.confidence),
            "invalid class confidence"
        );
        if let Some(index) = top.iter().position(|old| old.class_id == item.class_id) {
            if item.confidence <= top[index].confidence {
                continue;
            }
            top.remove(index);
        }
        let index = top.partition_point(|old| {
            old.confidence > item.confidence
                || (old.confidence == item.confidence && old.class_id < item.class_id)
        });
        top.insert(index, item);
        top.truncate(3);
    }
    if top.is_empty() {
        return Ok("No predictions".to_owned());
    }
    let room = 78 / top.len() - 9;
    let names = top
        .into_iter()
        .map(|item| {
            format!(
                "{} {:.1}%",
                xml(&short(&item.class_name, room)),
                item.confidence * 100.0
            )
        })
        .collect::<Vec<_>>()
        .join("   ·   ");
    Ok(format!("Peak {kind} scores   ·   {names}"))
}

#[derive(Clone, Copy)]
struct Rect {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

impl Rect {
    fn overlaps(&self, other: &Self) -> bool {
        self.x < other.x + other.w
            && other.x < self.x + self.w
            && self.y < other.y + other.h
            && other.y < self.y + self.h
    }
}

fn strongest<T>(events: &[T], score: impl Fn(&T) -> f32) -> Vec<&T> {
    let mut top: Vec<&T> = Vec::new();
    for event in events {
        let index = top.partition_point(|old| score(old) >= score(event));
        if index < MAX_EVENTS {
            top.insert(index, event);
            top.truncate(MAX_EVENTS);
        }
    }
    top
}

fn label_width(text: &str) -> f64 {
    18.0 + text
        .chars()
        .map(|ch| if ch.is_ascii() { 10.0 } else { 16.0 })
        .sum::<f64>()
}

// Keep time-only annotations below the spectrogram. Assign each bar to
// the first lane with space for both its interval and its label.
fn segment_bars(events: &[Segment], duration: f64) -> Result<(String, usize)> {
    const COLORS: [&str; 6] = [
        "#006d63", "#9b5b00", "#536b02", "#84289d", "#ae460d", "#20549e",
    ];
    const LANE: usize = 38;
    for event in events {
        event.interval().validate()?;
        ensure!(
            event.end_time <= duration as f32 && (0.0..=1.0).contains(&event.confidence),
            "segment outside recording or invalid confidence"
        );
    }
    let mut top = strongest(events, |e| e.confidence);
    top.sort_by(|a, b| a.start_time.total_cmp(&b.start_time));
    let mut svg = String::new();
    let mut ends = Vec::new();
    for event in top {
        let x = LEFT + WIDTH * f64::from(event.start_time) / duration;
        let w = (WIDTH * f64::from(event.end_time - event.start_time) / duration).max(0.001);
        let score = event.confidence * 100.0;
        let text = format!("{} {score:.1}%", short(&event.class_name, 24));
        let half = label_width(&text) / 2.0;
        let center = (x + w / 2.0).clamp(LEFT + half, LEFT + WIDTH - half);
        let left = x.min(center - half);
        let right = (x + w).max(center + half);
        let lane = ends
            .iter()
            .position(|&end| end + 4.0 <= left)
            .unwrap_or(ends.len());
        if lane == ends.len() {
            ends.push(right);
        } else {
            ends[lane] = right;
        }
        let y = 462 + lane * LANE;
        let color = COLORS[event.class_id % COLORS.len()];
        writeln!(
            svg,
            r#"<g fill="{color}">
<title>{} · {score:.1}% peak · {:.4}–{:.4} s</title>
<rect x="{x:.3}" y="{y}" width="{w:.3}" height="8" rx="2" stroke="{color}"/>
<text x="{center:.2}" y="{}" text-anchor="middle" font-family="Consolas, DejaVu Sans Mono, monospace" font-size="15" font-weight="700">{}</text>
</g>"#,
            xml(&short(&event.class_name, 120)),
            event.start_time,
            event.end_time,
            y + 26,
            xml(&text)
        )?;
    }
    Ok((svg, LANE * ends.len()))
}

fn annotate(svg: &mut String, events: &[Detection], duration: f64, nyquist: f64) -> Result<()> {
    for event in events {
        ensure!(
            (0.0..=1.0).contains(&event.confidence)
                && event.start_time >= 0.0
                && event.start_time < event.end_time
                && event.end_time <= duration as f32
                && event.low_freq >= 0.0
                && event.low_freq < event.high_freq
                && event.high_freq <= nyquist as f32,
            "detection outside recording or invalid confidence"
        );
    }
    let top = strongest(events, |e| e.confidence);

    const COLORS: [&str; 6] = [
        "#55ffdf", "#ffda67", "#c5ff76", "#efaaff", "#ffb08f", "#93d5ff",
    ];
    let mut boxes = Vec::new();
    for event in &top {
        let color = COLORS[event.class_id % COLORS.len()];
        let bounds = Rect {
            x: LEFT + WIDTH * f64::from(event.start_time) / duration,
            y: TOP + HEIGHT * (1.0 - f64::from(event.high_freq) / nyquist),
            w: (WIDTH * f64::from(event.end_time - event.start_time) / duration).max(0.001),
            h: (HEIGHT * f64::from(event.high_freq - event.low_freq) / nyquist).max(0.001),
        };
        let Rect { x, y, w, h } = bounds;
        boxes.push(bounds);
        let name = xml(&short(&event.class_name, 120));
        let geometry = format!(r#"x="{x:.3}" y="{y:.3}" width="{w:.3}" height="{h:.3}""#);
        writeln!(
            svg,
            r##"<g fill="none">
<title>{name} · {:.1}% · {:.4}–{:.4} s · {:.1}–{:.1} Hz</title>
<rect {geometry} stroke="#08112e" stroke-width="4.5"/>
<rect {geometry} stroke="{color}" stroke-width="2.5"/>
</g>"##,
            event.confidence * 100.0,
            event.start_time,
            event.end_time,
            event.low_freq,
            event.high_freq
        )?;
    }

    // Prefer labels outside their events. Leave only the tooltip
    // when the label would obscure another detection or a stronger label.
    let mut occupied = boxes.clone();
    for (i, (event, bounds)) in top.iter().zip(boxes).enumerate() {
        let color = COLORS[event.class_id % COLORS.len()];
        let text = format!(
            "{} {:.0}%",
            short(&event.class_name, 24),
            100.0 * event.confidence
        );
        let w = label_width(&text);
        let h = 27.0;
        let x = bounds.x.min(LEFT + WIDTH - w);
        for y in [
            bounds.y - h - 4.0,
            bounds.y + bounds.h + 4.0,
            bounds.y + 4.0,
        ] {
            let chip = Rect { x, y, w, h };
            if y >= TOP
                && y + h <= TOP + HEIGHT
                && !occupied
                    .iter()
                    .enumerate()
                    .any(|(j, other)| i != j && other.overlaps(&chip))
            {
                occupied.push(chip);
                writeln!(
                    svg,
                    r##"<rect x="{x:.2}" y="{y:.2}" width="{w}" height="{h}" rx="4" fill="{color}"/>
<text x="{:.2}" y="{:.2}" text-anchor="middle" fill="#101830" font-family="Consolas, DejaVu Sans Mono, monospace" font-size="16" font-weight="700">{}</text>"##,
                    x + w / 2.0,
                    y + 19.0,
                    xml(&text)
                )?;
                break;
            }
        }
    }
    Ok(())
}
