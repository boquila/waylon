use waylon::{
    Detection, ModelTask, Result, Segment, WindowScores,
    dataset::{Event, Interval},
    metrics::Metrics,
};

fn metrics(task: ModelTask, n: usize) -> Result<Metrics> {
    Metrics::new(task, (0..n).map(|id| id.to_string()).collect(), 0.5)
}

fn event(id: usize, start: f32, end: f32) -> Event {
    Event {
        class_id: id,
        start_time: start,
        end_time: end,
        low_freq: 20_000.0,
        high_freq: 40_000.0,
    }
}

fn detection(e: Event, confidence: f32) -> Detection {
    Detection {
        class_id: e.class_id,
        class_name: e.class_id.to_string(),
        confidence,
        start_time: e.start_time,
        end_time: e.end_time,
        low_freq: e.low_freq,
        high_freq: e.high_freq,
    }
}

fn check(value: Option<f64>, expected: f64) {
    let value = value.expect("expected a defined metric");
    assert!(
        (value - expected).abs() < 1e-10,
        "got {value}, expected {expected}"
    );
}

fn interval(class_id: usize, start_time: f32, end_time: f32) -> Interval {
    Interval {
        class_id,
        start_time,
        end_time,
    }
}

fn segment(i: Interval) -> Segment {
    Segment {
        class_id: i.class_id,
        class_name: i.class_id.to_string(),
        confidence: 0.8,
        start_time: i.start_time,
        end_time: i.end_time,
    }
}

fn frame(start_time: f32, end_time: f32, scores: &[f32]) -> WindowScores {
    WindowScores {
        start_time,
        end_time,
        scores: scores.to_vec(),
    }
}

#[test]
fn segment_matching_can_reassign_an_earlier_match() -> Result<()> {
    // Both predictions fit the first reference, but only the earlier
    // prediction fits the second. A greedy assignment loses one match.
    let truth = [interval(0, 0.62, 1.0), interval(0, 0.65, 0.84)];
    let a = segment(interval(0, 0.55, 0.8));
    let b = segment(interval(0, 0.81, 1.15));
    let mut m = metrics(ModelTask::Segment, 1)?;
    let frames = [frame(0., 1.2, &[0.8])];
    m.update_segments(&truth, &[b, a.clone()], &frames)?;
    m.update_segments(&truth[..1], &[], &frames)?;
    m.update_segments(&[], &[a], &frames)?;
    let stats = m.finish()?;
    assert_eq!(stats.recordings, 3);
    assert_eq!(stats.classes[0].true_positives, 2);
    check(stats.f1, 2. / 3.);
    check(stats.map, 2. / 3.);
    Ok(())
}

#[test]
fn event_collars_are_inclusive_and_offsets_use_reference_duration() -> Result<()> {
    let truth = [
        interval(0, 1., 1.5),
        interval(1, 2., 5.),
        interval(2, 5., 5.25),
        interval(3, 7., 10.),
    ];
    let events = [
        segment(interval(0, 1.2, 1.7)),
        segment(interval(1, 1.8, 5.6)),
        segment(interval(2, 5.2001, 5.25)),
        segment(interval(3, 7., 10.6001)),
    ];
    let mut m = metrics(ModelTask::Segment, 4)?;
    m.update_segments(&truth, &events, &[frame(0., 11., &[0.8; 4])])?;
    let stats = m.finish()?;
    check(stats.f1, 0.5);
    for (class, expected) in stats.classes.iter().zip([1, 1, 0, 0]) {
        assert_eq!(class.true_positives, expected);
    }
    Ok(())
}

#[test]
fn segment_f1_counts_events_and_frame_ap_groups_ties_independently() -> Result<()> {
    let truth = [
        interval(0, 0.85, 1.1),
        interval(0, 1., 1.4),
        interval(1, 2., 3.),
    ];
    let predictions = [
        segment(truth[0]),
        segment(truth[0]),
        segment(truth[2]),
        segment(interval(2, 0., 1.)),
    ];
    let frames = [
        frame(0., 1., &[0.8, 0.3, 0.6, 0.]),
        frame(1., 2., &[0.2, 0.3, 0.6, 0.]),
        frame(2., 3., &[0.8, 0.3, 0.6, 0.]),
    ];
    for (threshold, f1, macro_f1) in [(0.25, 4. / 7., 0.5), (0.95, 0., 0.)] {
        let names = (0..4).map(|id| id.to_string()).collect();
        let mut m = Metrics::new(ModelTask::Segment, names, threshold)?;
        m.update_segments(&truth, &predictions, &frames)?;
        let stats = m.finish_validation()?;
        check(stats.f1, f1);
        check(stats.macro_f1, macro_f1);
        assert_eq!(stats.classes[0].support, 2);
        check(stats.classes[0].ap, 7. / 12.);
        check(stats.classes[1].ap, 1. / 3.);
        assert!(stats.classes[2].ap.is_none() && stats.classes[3].ap.is_none());
        check(stats.map, 11. / 24.);
        assert_eq!(stats.fitness(), stats.map.unwrap());
        assert!(stats.best_f1.is_none() && stats.best_confidence.is_none());
        assert!(stats.to_string().contains("frame mAP"));
    }
    Ok(())
}

#[test]
fn segment_validation_redecodes_events_and_includes_the_configured_cutoff() -> Result<()> {
    let truth = [interval(0, 0., 0.3), interval(0, 0.6, 0.65)];
    for (confidence, peak, expected) in [(0.25, 0.8, 0.8), (0.33, 0.33, 0.33)] {
        let frames = [
            frame(0., 0.3, &[0.9]),
            frame(0.3, 0.6, &[0.31]),
            frame(0.6, 0.65, &[peak]),
        ];
        let events = if confidence <= 0.31 {
            vec![segment(interval(0, 0., 0.65))]
        } else {
            vec![segment(truth[0]), segment(truth[1])]
        };
        let evaluate = || -> Result<Metrics> {
            let mut m = Metrics::new(ModelTask::Segment, vec!["a".into()], confidence)?;
            m.update_segments(&truth, &events, &frames)?;
            Ok(m)
        };
        let val = evaluate()?.finish_validation()?;
        check(val.best_f1, 1.);
        assert_eq!(val.best_confidence, Some(expected));
        assert!(val.to_string().contains("best event F1"));
        let test = evaluate()?.finish()?;
        assert!(test.best_f1.is_none() && test.best_confidence.is_none());
        assert_eq!(test.f1, val.f1);
        assert_eq!(test.map, val.map);
        assert_eq!(test.classes, val.classes);
    }
    Ok(())
}

#[test]
fn invalid_segments_and_frames_do_not_mutate_the_report() -> Result<()> {
    let mut m = metrics(ModelTask::Segment, 1)?;
    let truth = interval(0, 0., 1.);
    let good = frame(0., 1., &[0.9]);
    let frames = std::slice::from_ref(&good);
    assert!(m.update_scores(&[0], &[0.9]).is_err());
    assert!(
        metrics(ModelTask::Tag, 1)?
            .update_segments(&[], &[], frames)
            .is_err()
    );
    assert!(m.update_segments(&[truth], &[], &[]).is_err());
    for bad in [
        frame(0.9, 1.1, &[0.2]),
        frame(1., 1., &[0.2]),
        frame(1., 2., &[]),
        frame(1., 2., &[f32::NAN]),
    ] {
        assert!(
            m.update_segments(&[truth], &[], &[good.clone(), bad])
                .is_err()
        );
    }
    for bad in [interval(1, 0., 1.), interval(0, -0.1, 1.)] {
        assert!(m.update_segments(&[truth, bad], &[], frames).is_err());
        assert!(
            m.update_segments(&[truth], &[segment(bad)], frames)
                .is_err()
        );
    }
    let mut bad = segment(truth);
    bad.confidence = f32::NAN;
    assert!(m.update_segments(&[truth], &[bad], frames).is_err());
    m.update_segments(&[], &[], frames)?;
    let stats = m.finish_validation()?;
    assert_eq!(stats.recordings, 1);
    assert_eq!(stats.classes[0].support, 0);
    assert!(stats.map.is_none() && stats.macro_f1.is_none());
    assert_eq!(stats.fitness(), 0.);
    Ok(())
}

#[test]
fn classification_uses_ranked_ids_and_only_represented_classes_for_f1() -> Result<()> {
    let mut m = metrics(ModelTask::Classify, 6)?;
    m.update_scores(&[0], &[1.0 / 6.0; 6])?;
    m.update_scores(&[5], &[1.0 / 6.0; 6])?;
    m.update_scores(&[1], &[0.6, 0.4, 0.0, 0.0, 0.0, 0.0])?;
    let stats = m.finish_validation()?;
    check(stats.top1, 1.0 / 3.0);
    check(stats.top5, 2.0 / 3.0);
    check(stats.macro_f1, 1.0 / 6.0);
    assert_eq!(stats.fitness(), stats.top1.unwrap());
    assert_eq!(stats.classes[0].predictions, 3);
    assert_eq!(stats.classes[0].true_positives, 1);
    assert_eq!(stats.classes[0].f1, 0.5);
    assert!(stats.map.is_none());
    assert!(stats.best_confidence.is_none() && stats.best_f1.is_none());
    Ok(())
}

#[test]
fn tag_ap_groups_ties_and_micro_counts_include_false_alarms_on_absent_classes() -> Result<()> {
    for (threshold, expected_f1) in [(0.5, 0.5), (0.95, 0.0)] {
        let mut m = Metrics::new(
            ModelTask::Tag,
            vec!["a".into(), "b".into(), "c".into()],
            threshold,
        )?;
        m.update_scores(&[0], &[0.9, 0.5, 0.6])?;
        m.update_scores(&[1], &[0.8, 0.5, 0.1])?;
        m.update_scores(&[0], &[0.2, 0.1, 0.1])?;
        let stats = m.finish_validation()?;
        check(stats.classes[0].ap, 5.0 / 6.0);
        check(stats.classes[1].ap, 0.5);
        assert!(stats.classes[2].ap.is_none());
        check(stats.map, 2.0 / 3.0);
        assert_eq!(stats.fitness(), stats.map.unwrap());
        check(stats.f1, expected_f1);
        check(stats.best_f1, 2.0 / 3.0);
        assert_eq!(stats.best_confidence, Some(0.2));
        if threshold == 0.5 {
            check(stats.precision, 2.0 / 5.0);
            check(stats.recall, 2.0 / 3.0);
        }
    }
    Ok(())
}

#[test]
fn shared_cutoff_groups_ties_across_classes_and_recordings() -> Result<()> {
    let mut m = metrics(ModelTask::Tag, 3)?;
    m.update_scores(&[2], &[0.6, 0.6, 0.6])?;
    m.update_scores(&[], &[0.1, 0.1, 0.6])?;
    let stats = m.finish_validation()?;
    // Both absent classes and the second recording contribute false positives.
    check(stats.best_f1, 2.0 / 5.0);
    assert_eq!(stats.best_confidence, Some(0.6));

    let mut zero = metrics(ModelTask::Tag, 2)?;
    zero.update_scores(&[1], &[-0.0, 0.0])?;
    let stats = zero.finish_validation()?;
    check(stats.best_f1, 2.0 / 3.0);
    assert_eq!(stats.best_confidence, Some(0.0));
    Ok(())
}

#[test]
fn equally_good_tag_cutoffs_prefer_the_highest_confidence() -> Result<()> {
    let mut m = metrics(ModelTask::Tag, 4)?;
    m.update_scores(&[0, 3], &[0.9, 0.8, 0.7, 0.6])?;
    let stats = m.finish_validation()?;
    check(stats.best_f1, 2.0 / 3.0);
    assert_eq!(stats.best_confidence, Some(0.9));
    check(stats.precision, 0.5);
    check(stats.recall, 1.0);
    Ok(())
}

#[test]
fn detection_cutoff_uses_iou_fifty_without_changing_average_precision() -> Result<()> {
    let target = event(0, 0.0, 1.0);
    let half = event(0, 0.0, 0.5);
    let mut m = metrics(ModelTask::Detect, 2)?;
    m.update_detections(
        &[target],
        &[
            detection(event(1, 0.0, 1.0), 0.7),
            detection(half, 0.35),
            detection(target, 0.34),
        ],
    )?;
    let stats = m.finish_validation()?;
    check(stats.f1, 0.0);
    check(stats.best_f1, 2.0 / 3.0);
    assert_eq!(stats.best_confidence, Some(0.35));
    check(stats.map50, 1.0);
    check(stats.map50_95, 0.55);
    Ok(())
}

#[test]
fn duplicates_are_false_positives_and_prediction_order_is_by_confidence() -> Result<()> {
    let mut m = metrics(ModelTask::Detect, 2)?;
    let a = event(0, 0.0, 1.0);
    let b = event(0, 2.0, 3.0);
    let wrong_class = event(1, 0.0, 1.0);
    m.update_detections(
        &[a, b],
        &[
            detection(b, 0.6),
            detection(a, 0.8),
            detection(a, 0.7),
            detection(wrong_class, 0.9),
        ],
    )?;
    let stats = m.finish()?;
    let ap = (51.0 + 50.0 * 2.0 / 3.0) / 101.0;
    check(stats.map50, ap);
    check(stats.map50_95, ap);
    check(stats.precision, 0.5);
    check(stats.recall, 1.0);
    assert_eq!(stats.classes[0].true_positives, 2);
    assert_eq!(stats.classes[1].true_positives, 0);
    assert!(stats.classes[1].ap50.is_none());
    Ok(())
}

#[test]
fn detections_never_match_another_recording_and_frequency_counts_toward_iou() -> Result<()> {
    let mut m = metrics(ModelTask::Detect, 1)?;
    let reference = event(0, 1.0, 2.0);
    let cropped = Event {
        high_freq: 35_000.0,
        ..reference
    };
    m.update_detections(&[], &[detection(reference, 0.95)])?;
    m.update_detections(&[reference], &[detection(cropped, 0.4)])?;
    let stats = m.finish()?;
    check(stats.map50, 0.5);
    check(stats.map50_95, 0.5 * 6.0 / 10.0);
    check(stats.recall, 0.0);
    assert_eq!(stats.fitness(), stats.map50_95.unwrap());
    Ok(())
}

#[test]
fn each_threshold_matches_the_best_unclaimed_target_independently() -> Result<()> {
    let mut m = metrics(ModelTask::Detect, 1)?;
    let a = event(0, 0.0, 1.0);
    let b = event(0, 0.25, 1.25);
    // The higher score takes A through 0.80. The second prediction can
    // take B through 0.60, and claims A at 0.85 and above.
    m.update_detections(
        &[b, a],
        &[detection(event(0, 0.0, 0.8), 0.8), detection(a, 0.7)],
    )?;
    let stats = m.finish()?;
    check(stats.map50, 1.0);
    check(
        stats.map50_95,
        0.3 + 0.4 * 51.0 / 101.0 + 0.3 * 51.0 / 202.0,
    );
    Ok(())
}

#[test]
fn no_truth_and_no_predictions_are_distinct_cases() -> Result<()> {
    for task in [ModelTask::Tag, ModelTask::Detect] {
        let mut m = metrics(task, 1)?;
        match task {
            ModelTask::Tag => m.update_scores(&[], &[0.0])?,
            _ => m.update_detections(&[], &[])?,
        }
        let stats = m.finish_validation()?;
        assert!(stats.map.is_none() && stats.map50_95.is_none());
        assert!(stats.best_f1.is_none() && stats.best_confidence.is_none());
        assert_eq!(stats.fitness(), 0.0);
        check(stats.f1, 0.0);
        assert!(stats.to_string().contains("n/a"));
    }
    let mut m = metrics(ModelTask::Detect, 1)?;
    m.update_detections(&[event(0, 0.1, 0.5)], &[])?;
    let stats = m.finish_validation()?;
    check(stats.map50, 0.0);
    check(stats.map50_95, 0.0);
    assert!(stats.best_f1.is_none() && stats.best_confidence.is_none());
    Ok(())
}

#[test]
fn invalid_inputs_fail_without_altering_counts() -> Result<()> {
    assert!(metrics(ModelTask::Tag, 0).is_err());
    assert!(metrics(ModelTask::Embeddings, 2).is_err());
    assert!(metrics(ModelTask::Tag, 1)?.finish().is_err());
    let mut tags = metrics(ModelTask::Tag, 1)?;
    assert!(tags.update_scores(&[0, 0], &[0.2]).is_err());
    assert!(tags.update_scores(&[1], &[0.1]).is_err());
    assert!(tags.update_scores(&[0], &[f32::NAN]).is_err());
    assert!(tags.update_scores(&[], &[]).is_err());
    assert!(tags.update_detections(&[], &[]).is_err());
    tags.update_scores(&[0], &[0.5])?;
    let summary = tags.finish()?;
    assert_eq!(summary.recordings, 1);
    assert_eq!(summary.classes[0].support, 1);
    check(summary.f1, 1.0);

    let mut events = metrics(ModelTask::Detect, 1)?;
    let a = event(0, 0.0, 1.0);
    assert!(
        events
            .update_detections(&[a], &[detection(a, 1.1)])
            .is_err()
    );
    assert!(
        events
            .update_detections(&[a, event(1, 1.0, 2.0)], &[])
            .is_err()
    );
    assert!(
        events
            .update_detections(&[a], &[detection(event(0, 1.0, 0.0), 0.6)])
            .is_err()
    );
    events.update_detections(&[a], &[detection(a, 0.5)])?;
    let summary = events.finish()?;
    assert_eq!(summary.recordings, 1);
    assert_eq!(summary.classes[0].support, 1);
    check(summary.f1, 1.0);
    Ok(())
}
