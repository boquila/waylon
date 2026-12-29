use crate::dataset::{Event, Interval};
use serde::{Deserialize, Serialize};

/// A time-frequency box in source seconds and hertz, clipped to real audio.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Detection {
    pub class_id: usize,
    pub class_name: String,
    pub confidence: f32,
    pub start_time: f32,
    pub end_time: f32,
    pub low_freq: f32,
    pub high_freq: f32,
}

impl Detection {
    pub fn event(&self) -> Event {
        Event {
            class_id: self.class_id,
            start_time: self.start_time,
            end_time: self.end_time,
            low_freq: self.low_freq,
            high_freq: self.high_freq,
        }
    }
}

/// One contiguous run of active frames in source seconds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub class_id: usize,
    pub class_name: String,
    /// Peak class probability inside the interval.
    pub confidence: f32,
    pub start_time: f32,
    pub end_time: f32,
}

impl Segment {
    pub fn interval(&self) -> Interval {
        Interval {
            class_id: self.class_id,
            start_time: self.start_time,
            end_time: self.end_time,
        }
    }
}

/// Area intersection over union in seconds × Hz, independent of class ID.
pub fn event_iou(a: &Event, b: &Event) -> f32 {
    let time = (a.end_time.min(b.end_time) - a.start_time.max(b.start_time)).max(0.0);
    let freq = (a.high_freq.min(b.high_freq) - a.low_freq.max(b.low_freq)).max(0.0);
    let area =
        |e: &Event| (e.end_time - e.start_time).max(0.0) * (e.high_freq - e.low_freq).max(0.0);
    let overlap = time * freq;
    let union = area(a) + area(b) - overlap;
    if union > 0.0 {
        (overlap / union).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// A softmax class or independent sigmoid tag within a recording window.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Classification {
    pub class_id: usize,
    pub class_name: String,
    pub confidence: f32,
    pub start_time: f32,
    pub end_time: f32,
}

/// Flattened channel-major features for a window.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PatchEmbeddings {
    /// Channels, ascending frequency bins, time frames.
    pub shape: [usize; 3],
    pub values: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WindowEmbedding {
    pub start_time: f32,
    pub end_time: f32,
    pub embedding: Vec<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub patch_embeddings: Option<PatchEmbeddings>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Embeddings {
    /// Arithmetic mean of the per-window representations.
    pub audio_embedding: Vec<f32>,
    pub windows: Vec<WindowEmbedding>,
}

impl Embeddings {
    pub(crate) fn from_windows(windows: Vec<WindowEmbedding>) -> Self {
        let mut mean = vec![0.; windows.first().map_or(0, |w| w.embedding.len())];
        for window in &windows {
            for (sum, &value) in mean.iter_mut().zip(&window.embedding) {
                *sum += value;
            }
        }
        for value in &mut mean {
            *value /= windows.len() as f32;
        }
        Self {
            audio_embedding: mean,
            windows,
        }
    }
}

/// Typed predictions selected from the task stored in the model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Prediction {
    Classifications(Vec<Classification>),
    Tags(Vec<Classification>),
    Detections(Vec<Detection>),
    Segments(Vec<Segment>),
    Embeddings(Embeddings),
}

impl Prediction {
    pub fn classifications(&self) -> Option<&[Classification]> {
        match self {
            Self::Classifications(list) | Self::Tags(list) => Some(list),
            _ => None,
        }
    }
    pub fn tags(&self) -> Option<&[Classification]> {
        match self {
            Self::Tags(list) => Some(list),
            _ => None,
        }
    }
    pub fn detections(&self) -> Option<&[Detection]> {
        match self {
            Self::Detections(list) => Some(list),
            _ => None,
        }
    }
    pub fn segments(&self) -> Option<&[Segment]> {
        match self {
            Self::Segments(list) => Some(list),
            _ => None,
        }
    }
    pub fn embeddings(&self) -> Option<&Embeddings> {
        match self {
            Self::Embeddings(e) => Some(e),
            _ => None,
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Self::Classifications(list) | Self::Tags(list) => list.len(),
            Self::Detections(list) => list.len(),
            Self::Segments(list) => list.len(),
            Self::Embeddings(e) => e.windows.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
