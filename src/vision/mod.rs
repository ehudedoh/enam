//! Screen vision core: captured frames, preprocessing, change detection,
//! bounded frame memory and adaptive observation scheduling.

pub mod capture;
pub mod change;
pub mod frame;
pub mod observation;
pub mod policy;
pub mod preprocess;
pub mod queue;
pub mod runtime;

pub use change::{detect_changes, ChangeConfig, ChangeDetector, ChangeReport};
pub use frame::{CaptureBackendKind, Frame, FrameError, FrameFormat, FrameMetadata};
pub use policy::{ObservationPolicy, ObservationPolicyConfig};
pub use preprocess::{
    EncodedImage, EncodedImageFormat, PreprocessConfig, PreprocessMode, PreprocessedFrame,
    Preprocessor,
};
pub use queue::{FrameQueue, ProcessedFrame, QueuePush};
