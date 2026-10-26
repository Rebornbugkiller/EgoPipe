import pyarrow.parquet as pq

from ego_pipeline.precheck.observations import ObservationStreams


def test_row_groups_keep_every_frame_and_nulls(tmp_path):
    streams = ObservationStreams(tmp_path)
    for index in range(4100):
        streams.frame(
            {
                "frame_index": index,
                "timestamp_s": index / 10,
                "pts": index,
                "time_base": "1/10",
                "duration_s": 0.1,
                "status": "valid",
            },
            {
                "sampled": index % 10 == 0,
                "measurement_state": "complete" if index % 10 == 0 else "not_sampled",
                "brightness_mean": 123.0 if index % 10 == 0 else None,
            },
        )
    streams.close()
    file = pq.ParquetFile(tmp_path / "metrics.parquet")
    assert file.metadata.num_rows == 4100 and file.num_row_groups == 2
    rows = file.read().to_pylist()
    assert rows[4096]["brightness_mean"] is None and rows[4090]["brightness_mean"] == 123.0
