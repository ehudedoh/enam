//! Adaptive observation policy: capture frequency follows desktop activity.
//!
//! Changing frames speed capture up toward the mode's minimum interval while
//! duplicate/static frames back off toward the maximum, keeping idle desktop
//! periods cheap and active interaction responsive.

use std::time::Duration;

use super::preprocess::PreprocessMode;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObservationPolicyConfig {
    pub mode: PreprocessMode,
    pub base_interval: Duration,
    pub min_interval: Duration,
    pub max_interval: Duration,
}

impl ObservationPolicyConfig {
    pub fn for_mode(mode: PreprocessMode) -> Self {
        match mode {
            PreprocessMode::LowResource => Self {
                mode,
                base_interval: Duration::from_millis(2000),
                min_interval: Duration::from_millis(1000),
                max_interval: Duration::from_millis(5000),
            },
            PreprocessMode::Balanced => Self {
                mode,
                base_interval: Duration::from_millis(1000),
                min_interval: Duration::from_millis(300),
                max_interval: Duration::from_millis(4000),
            },
            PreprocessMode::HighDetail => Self {
                mode,
                base_interval: Duration::from_millis(500),
                min_interval: Duration::from_millis(150),
                max_interval: Duration::from_millis(2000),
            },
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.min_interval.is_zero() {
            return Err("minimum observation interval must be greater than zero".to_string());
        }
        if self.base_interval < self.min_interval {
            return Err("base observation interval must be >= min interval".to_string());
        }
        if self.max_interval < self.base_interval {
            return Err("max observation interval must be >= base interval".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct ObservationPolicy {
    config: ObservationPolicyConfig,
    current_interval: Duration,
    last_changed: Option<bool>,
}

impl ObservationPolicy {
    pub fn new(config: ObservationPolicyConfig) -> Result<Self, String> {
        config.validate()?;
        Ok(Self {
            current_interval: config.base_interval,
            config,
            last_changed: None,
        })
    }

    pub fn for_mode(mode: PreprocessMode) -> Result<Self, String> {
        Self::new(ObservationPolicyConfig::for_mode(mode))
    }

    pub fn config(&self) -> &ObservationPolicyConfig {
        &self.config
    }

    pub fn current_interval(&self) -> Duration {
        self.current_interval
    }

    pub fn last_changed(&self) -> Option<bool> {
        self.last_changed
    }

    /// Feed the outcome of the latest observation and return how long to wait
    /// before the next capture.
    pub fn record(&mut self, changed: bool) -> Duration {
        self.last_changed = Some(changed);
        let next = if changed {
            Duration::from_secs_f64(self.current_interval.as_secs_f64() * 0.75)
        } else {
            Duration::from_secs_f64(self.current_interval.as_secs_f64() * 1.5)
        };
        self.current_interval = next.clamp(self.config.min_interval, self.config.max_interval);
        self.current_interval
    }

    pub fn reset(&mut self) {
        self.current_interval = self.config.base_interval;
        self.last_changed = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_changes_speed_up_and_idle_slows_down() {
        let mut policy = ObservationPolicy::for_mode(PreprocessMode::Balanced).unwrap();
        assert_eq!(policy.current_interval(), Duration::from_millis(1000));

        let faster = policy.record(true);
        assert!(faster < Duration::from_millis(1000));
        let slower = policy.record(false);
        assert!(slower > faster);

        for _ in 0..20 {
            policy.record(true);
        }
        assert_eq!(policy.current_interval(), Duration::from_millis(300));

        for _ in 0..20 {
            policy.record(false);
        }
        assert_eq!(policy.current_interval(), Duration::from_millis(4000));
    }

    #[test]
    fn low_resource_is_slower_than_high_detail() {
        let low = ObservationPolicyConfig::for_mode(PreprocessMode::LowResource);
        let balanced = ObservationPolicyConfig::for_mode(PreprocessMode::Balanced);
        let high = ObservationPolicyConfig::for_mode(PreprocessMode::HighDetail);
        assert!(low.base_interval > balanced.base_interval);
        assert!(balanced.base_interval > high.base_interval);
        assert!(low.min_interval >= balanced.min_interval);
        assert!(low.max_interval >= balanced.max_interval);
    }

    #[test]
    fn reset_restores_base_interval() {
        let mut policy = ObservationPolicy::for_mode(PreprocessMode::HighDetail).unwrap();
        policy.record(true);
        assert!(policy.current_interval() < policy.config().base_interval);
        policy.reset();
        assert_eq!(policy.current_interval(), policy.config().base_interval);
        assert_eq!(policy.last_changed(), None);
    }

    #[test]
    fn invalid_policy_config_is_rejected() {
        let mut config = ObservationPolicyConfig::for_mode(PreprocessMode::Balanced);
        config.min_interval = Duration::ZERO;
        assert!(ObservationPolicy::new(config).is_err());
        let mut config = ObservationPolicyConfig::for_mode(PreprocessMode::Balanced);
        config.max_interval = Duration::from_millis(100);
        assert!(ObservationPolicy::new(config).is_err());
    }
}
