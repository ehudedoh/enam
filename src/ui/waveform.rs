//! Live microphone waveform drawn with Cairo from real RMS levels.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::f64::consts::PI;
use std::rc::Rc;

use gtk4 as gtk;
use gtk4::prelude::*;

const BAR_COUNT: usize = 12;
const BAR_WIDTH: i32 = 34;
const BAR_HEIGHT: i32 = 22;

pub struct Waveform {
    pub widget: gtk::DrawingArea,
    samples: Rc<RefCell<VecDeque<f32>>>,
}

impl Default for Waveform {
    fn default() -> Self {
        Self::new()
    }
}

impl Waveform {
    pub fn new() -> Self {
        let samples = Rc::new(RefCell::new(VecDeque::from(vec![0.0f32; BAR_COUNT])));
        let area = gtk::DrawingArea::new();
        area.set_content_width(BAR_WIDTH);
        area.set_content_height(BAR_HEIGHT);
        area.set_valign(gtk::Align::Center);

        let draw_samples = Rc::clone(&samples);
        area.set_draw_func(move |_, cr, width, height| {
            let samples = draw_samples.borrow();
            let count = samples.len().max(1) as f64;
            let gap = 2.0;
            let usable = f64::from(width) - gap * (count - 1.0);
            let bar_w = (usable / count).max(1.5);
            let max_h = (f64::from(height) - 4.0).max(4.0);
            let min_h = 2.0;

            cr.set_source_rgb(0.431, 0.659, 0.996);
            for (index, level) in samples.iter().enumerate() {
                let amplitude = level.clamp(0.0, 1.0).sqrt() as f64;
                let bar_h = (min_h + amplitude * (max_h - min_h)).min(max_h);
                let x = index as f64 * (bar_w + gap);
                let y = (f64::from(height) - bar_h) / 2.0;
                rounded_bar(cr, x, y, bar_w, bar_h);
                let _ = cr.fill();
            }
        });

        Self {
            widget: area,
            samples,
        }
    }

    /// Append a real audio level to the rolling history.
    pub fn push_level(&self, level: f32) {
        if let Ok(mut samples) = self.samples.try_borrow_mut() {
            if samples.len() >= BAR_COUNT {
                samples.pop_front();
            }
            samples.push_back(level.clamp(0.0, 1.0));
            self.widget.queue_draw();
        }
    }

    /// Clear the display when capture is inactive.
    pub fn reset(&self) {
        if let Ok(mut samples) = self.samples.try_borrow_mut() {
            samples.clear();
            samples.extend(std::iter::repeat_n(0.0f32, BAR_COUNT));
            self.widget.queue_draw();
        }
    }
}

fn rounded_bar(cr: &gtk::cairo::Context, x: f64, y: f64, w: f64, h: f64) {
    let radius = (w / 2.0).min(h / 2.0);
    cr.new_sub_path();
    cr.arc(x + w - radius, y + radius, radius, -PI / 2.0, 0.0);
    cr.arc(x + w - radius, y + h - radius, radius, 0.0, PI / 2.0);
    cr.arc(x + radius, y + h - radius, radius, PI / 2.0, PI);
    cr.arc(x + radius, y + radius, radius, PI, 3.0 * PI / 2.0);
    cr.close_path();
}
