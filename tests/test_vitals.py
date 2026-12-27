import logging
import os
import re
import shutil
import subprocess
import sys

import json
import numpy as np
import pandas as pd
import pytest

from vitabel import Vitals, __version__
from vitabel import Channel, Label, IntervalLabel
from vitabel.utils import loading
from vitabel.utils.helpers import compress_array, decompress_array

from tests.builders import (
    build_saveable_recording,
    write_synthetic_vital_file,
    write_synthetic_zoll_csv_pair,
    write_test_edfplus,
)
from tests.golden import assert_matches_golden, summarize_series, summarize_vitals


def compare_two_dictionaries(dict1, dict2):
    if dict1.keys() != dict2.keys():
        return False
    else:
        for key in dict1:
            if type(dict1[key]) is not type(dict2[key]):
                return False
            else:
                if isinstance(dict1[key], list):
                    return all(dict1[key] == dict2[key])
                elif isinstance(dict1[key], np.ndarray):
                    return (dict1[key] == dict2[key]).all()
                elif isinstance(dict1[key], dict):
                    return compare_two_dictionaries(dict1, dict2)
                else:
                    return dict1[key] == dict2[key]


def test_cardio_init():
    empty_cardio_object = Vitals()

    assert len(empty_cardio_object.channels) == 0
    assert len(empty_cardio_object.labels) == 0


def test_add_defibrillator_file_without_suffix(vitabel_test_data_dir):
    lifepak_dir = vitabel_test_data_dir
    file_path_no_suffix = lifepak_dir / "ZOLL_test_case"
    lifepak_recording = Vitals()

    with pytest.raises(
        FileNotFoundError, match="File not found in directory. Check path!"
    ):
        lifepak_recording.add_defibrillator_recording(file_path_no_suffix)


# NOTE: no test data is available for publication for the following formats:
# ZOLL XML, ZOLL CSV (only a synthetic case, see test_read_zoll_csv_without_cpr_data),
# Corpuls (BDF), and legacy cardio 1.x annotations (Vitals.add_old_cardio_label).


LP15_CHANNEL_NAMES = [
    "defibrillations_DeliveredEnergy",
    "defibrillations_Impedance",
    "impedance",
    "ecg_pads",
    "impedance_2",
    "heart_rate",
    "cc",
    "start_cpr",
    "stop_cpr",
]


def test_add_defibrillator_lifepak15(lifepak_vitals):
    assert lifepak_vitals.get_channel_names() == LP15_CHANNEL_NAMES
    assert all(not channel.is_empty() for channel in lifepak_vitals.channels)
    assert all(
        channel.metadata == {"Serial No": "LP1544688890", "source": "LP15"}
        for channel in lifepak_vitals.channels
    )
    assert lifepak_vitals.data.is_time_absolute()
    assert len(lifepak_vitals.metadata["Recording_files_added"]) == 1


def test_stryker_channels_have_plot_styles(lifepak_vitals, tmp_path):
    """The channels of the Stryker loaders (and the names the LIFEPAK loader
    renames to, except for metadata-like trend values) have a default plot
    style (#292)."""
    from vitabel.utils.constants import LP2channelnames_dict
    from vitabel.utils.stylesheet import DEFAULT_PLOT_STYLE

    for channel in lifepak_vitals.channels:
        assert channel.name in DEFAULT_PLOT_STYLE, channel.name
        assert channel.plotstyle == DEFAULT_PLOT_STYLE[channel.name]

    path = tmp_path / "truecpr_CprEventLog.xml"
    path.write_text(
        _cpr_event_log([("2024-01-01T10:01:00.500", 50.0, 100, False)]),
        encoding="utf-8",
    )
    recording = Vitals()
    recording.add_defibrillator_recording(path)
    assert all(channel.name in DEFAULT_PLOT_STYLE for channel in recording.channels)

    metadata_like = {
        "age",
        "airway",
        "vitals_ip1_lead",
        "vitals_ip2_lead",
        "compressions_per_cpr_interval",
        "ventillations_per_cpr_interval",
        "vent_pause_duration",
    }
    missing = (
        set(LP2channelnames_dict.values()) - metadata_like - set(DEFAULT_PLOT_STYLE)
    )
    assert missing == set()


def test_lifepak_ecg_channel_names():
    """A Combo Pads waveform must not overwrite a separate Paddles channel."""
    from vitabel.io._common import rename_channels
    from vitabel.utils.constants import LP2channelnames_dict

    leads = ["III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    names = ["Paddles", "Combo Pads", *leads, "Other"]
    raw = {name: pd.DataFrame({name: [i]}) for i, name in enumerate(names)}
    channels = rename_channels(raw, LP2channelnames_dict)
    expected = [
        "ecg_pads",
        "ecg_pads_combo",
        *(f"ecg_{lead.lower()}" for lead in leads),
        "Other",
    ]
    assert set(channels) == set(expected)
    for i, name in enumerate(expected):
        assert channels[name][name].tolist() == [i]


def test_add_defibrillator_lifepak15_keeps_constants_unchanged(
    lifepak_dir, tmp_path, caplog
):
    from vitabel.utils import constants

    # inject a trend data type that is not known yet
    for path in lifepak_dir.iterdir():
        shutil.copy(path, tmp_path)
    event_log = tmp_path / "LP15_CprEventLog.xml"
    event_log.write_text(
        event_log.read_text(encoding="utf-8").replace(
            'Type="SharedSyncMode"', 'Type="UnknownTrendType"', 1
        ),
        encoding="utf-8",
    )

    known_trend_data = list(constants.LP15_all_trend_data)
    Vitals().add_defibrillator_recording(tmp_path / "LP15_Continuous.xml")
    assert "New trend data type found: UnknownTrendType" in caplog.text
    assert constants.LP15_all_trend_data == known_trend_data


CODESTAT_NAMESPACE = "http://www.physiocontrol.com/code-stat/research-exporter"


def _write_codestat12_copy(lifepak_dir, target_dir, scale="1"):
    """Copy the LIFEPAK test recording, changed as CODE-STAT 12 exports are:
    all tags in an XML namespace, the pads channel called ``Paddles``, and
    (optionally) waveform values in device units with a ``Scale`` factor.
    """
    for path in lifepak_dir.iterdir():
        content = path.read_bytes()
        for root_tag in (b"<Report ", b"<ECGRecord "):
            content = content.replace(
                root_tag,
                root_tag + b'xmlns="' + CODESTAT_NAMESPACE.encode() + b'" ',
                1,
            )
        content = content.replace(
            b"<Channel>Paddles (Generic)</Channel>", b"<Channel>Paddles</Channel>"
        )
        content = content.replace(
            b"<Scale>1</Scale>", f"<Scale>{scale}</Scale>".encode()
        )
        (target_dir / path.name).write_bytes(content)
    return target_dir / "LP15_Continuous.xml"


def test_add_defibrillator_lifepak15_codestat12(lifepak_dir, lifepak_vitals, tmp_path):
    """CODE-STAT 12 exports (XML namespace, ``Paddles``) load like CODE-STAT 11
    ones (#308)."""
    recording = Vitals()
    recording.add_defibrillator_recording(_write_codestat12_copy(lifepak_dir, tmp_path))

    assert recording.get_channel_names() == LP15_CHANNEL_NAMES
    for channel in recording.channels:
        expected = lifepak_vitals.get_channel(channel.name)
        assert channel.metadata == expected.metadata
        actual_data, expected_data = channel.get_data(), expected.get_data()
        np.testing.assert_array_equal(actual_data.time_index, expected_data.time_index)
        if expected_data.data is None:
            assert actual_data.data is None
        else:
            np.testing.assert_array_equal(actual_data.data, expected_data.data)


def test_add_defibrillator_lifepak15_applies_waveform_scale(
    lifepak_dir, lifepak_vitals, tmp_path
):
    recording = Vitals()
    recording.add_defibrillator_recording(
        _write_codestat12_copy(lifepak_dir, tmp_path, scale="0.5")
    )
    for name in ["ecg_pads", "impedance"]:
        np.testing.assert_allclose(
            recording.get_channel(name).get_data().data,
            0.5 * lifepak_vitals.get_channel(name).get_data().data,
        )


def test_add_defibrillator_lifepak15_trend_data_file(lifepak_dir, tmp_path):
    """Trend values are read from ``_TrendData.xml`` instead of the
    ``_CprEventLog.xml`` if it exists; values listed in several events are kept
    once, and a status without values of its own channel is dropped."""
    _write_codestat12_copy(lifepak_dir, tmp_path)

    def event(time, values):
        entries = "".join(
            f'<Value DataType="Integer" Type="{key}">{value}</Value>'
            for key, value in values.items()
        )
        return (
            f'<Event Type="Trend"><AdjustedTime>{time}</AdjustedTime>'
            f"<Values>{entries}</Values></Event>"
        )

    events = [
        event("2023-01-11T11:00:00", {"VitalsHeartRate": 60, "VitalsSpCO": 3}),
        event("2023-01-11T11:00:01", {"VitalsHeartRate": 61}),
        # the same value again, listed in another event at the same time
        event("2023-01-11T11:00:01", {"VitalsHeartRate": 61}),
        event("2023-01-11T11:00:02", {"VitalsHeartRate": 62}),
        event("2023-01-11T11:00:02", {"VitalsIP1SystolicStatus": 0}),
    ]
    (tmp_path / "LP15_TrendData.xml").write_text(
        f'<Report Type="TrendData" xmlns="{CODESTAT_NAMESPACE}">'
        f"<Events>{''.join(events)}</Events></Report>",
        encoding="utf-8",
    )

    recording = Vitals()
    recording.add_defibrillator_recording(tmp_path / "LP15_Continuous.xml")

    names = recording.get_channel_names()
    assert "heart_rate" in names
    np.testing.assert_array_equal(recording.get_channel("spco").get_data().data, [3])
    assert not any("Status" in name for name in names)
    heart_rate = recording.get_channel("heart_rate").get_data()
    np.testing.assert_array_equal(heart_rate.data, [60, 61, 62])
    assert list(heart_rate.time_index) == list(
        pd.to_datetime(
            ["2023-01-11T11:00:00", "2023-01-11T11:00:01", "2023-01-11T11:00:02"]
        )
    )


def test_add_defibrillator_lifepak15_shock_with_missing_value(
    lifepak_dir, lifepak_vitals, tmp_path
):
    """A shock without impedance keeps the values of the other shocks aligned
    (the arrays had different lengths before, and loading failed)."""
    for path in lifepak_dir.iterdir():
        shutil.copy(path, tmp_path)
    event_log = tmp_path / "LP15_CprEventLog.xml"
    content = event_log.read_text(encoding="utf-8")
    first_impedance = re.search(
        r'<Value[^>]*Type="DefibVoltageCompImpedance">[^<]*</Value>', content
    )
    event_log.write_text(
        content[: first_impedance.start()] + content[first_impedance.end() :],
        encoding="utf-8",
    )

    recording = Vitals()
    recording.add_defibrillator_recording(tmp_path / "LP15_Continuous.xml")

    shocks, expected = recording.shocks(), lifepak_vitals.shocks()
    assert list(shocks.index) == list(expected.index)
    np.testing.assert_array_equal(
        shocks["DeliveredEnergy"], expected["DeliveredEnergy"]
    )
    assert np.isnan(shocks["Impedance"].iloc[0])
    np.testing.assert_array_equal(
        shocks["Impedance"].iloc[1:], expected["Impedance"].iloc[1:]
    )


def _cpr_event_log(compressions, namespace=CODESTAT_NAMESPACE):
    """A standalone CprEventLog (e.g. TrueCPR) with the given compressions
    ``(time, depth in mm, rate, deleted)``."""
    events = "".join(
        '<Event Type="DeviceCompression">'
        f"<AdjustedTime>{time}</AdjustedTime><Values>"
        f'<Value DataType="Decimal" Type="Depth">{depth}</Value>'
        f'<Value DataType="Decimal" Type="Rate">{rate}</Value>'
        f'<Value DataType="String" Type="DeletedByUser">'
        f"{'Yes' if deleted else 'No'}</Value>"
        "</Values></Event>"
        for time, depth, rate, deleted in compressions
    )
    xmlns = f' xmlns="{namespace}"' if namespace else ""
    return (
        f'<?xml version="1.0" encoding="UTF-8"?><CprEventLog{xmlns}>'
        "<RecordingDevice><SerialNumber>TRUECPR001</SerialNumber>"
        "<Model>TrueCPR</Model></RecordingDevice>"
        "<AdjustedPowerOn>2024-01-01T10:00:00</AdjustedPowerOn>"
        f"<Events>{events}</Events></CprEventLog>"
    )


@pytest.mark.parametrize("namespace", [CODESTAT_NAMESPACE, None])
def test_add_defibrillator_cpr_event_log_only(tmp_path, namespace):
    """Standalone CprEventLog exports (CPR feedback devices such as TrueCPR)
    give the compressions with depth (cm) and rate; deleted ones are skipped."""
    path = tmp_path / "truecpr_CprEventLog.xml"
    path.write_text(
        _cpr_event_log(
            [
                ("2024-01-01T10:01:00.500", 50.0, 100, False),
                ("2024-01-01T10:01:01.000", 30.0, 120, True),
                ("2024-01-01T10:01:01.100", 48.5, 98, False),
            ],
            namespace=namespace,
        ),
        encoding="utf-8",
    )

    recording = Vitals()
    recording.add_defibrillator_recording(path)

    assert recording.get_channel_names() == ["cc_depth", "cc_rate", "cc"]
    times = pd.to_datetime(["2024-01-01T10:01:00.500", "2024-01-01T10:01:01.100"])
    for name, values in [("cc_depth", [5.0, 4.85]), ("cc_rate", [100.0, 98.0])]:
        data = recording.get_channel(name).get_data()
        assert list(data.time_index) == list(times)
        np.testing.assert_allclose(data.data, values)
    assert list(recording.get_channel("cc").get_data().time_index) == list(times)
    assert recording.channels[0].metadata == {
        "Serial No": "TRUECPR001",
        "source": "TrueCPR",
    }


def test_add_defibrillator_cpr_event_log_without_compressions(tmp_path, caplog):
    path = tmp_path / "empty_CprEventLog.xml"
    path.write_text(_cpr_event_log([]), encoding="utf-8")
    recording = Vitals()
    recording.add_defibrillator_recording(path)
    assert recording.channels == []
    assert "No compressions found" in caplog.text


def test_cprdat_analysis_of_cpr_event_log(tmp_path):
    """The registry analysis works with compressions from a CPR feedback device:
    4 blocks of 30 compressions, separated by pauses of 20 s."""
    start = pd.Timestamp("2024-01-01T10:00:00")
    compressions = [
        (
            (start + pd.Timedelta(seconds=36.4 * block + i * 60 / 110)).isoformat(),
            52,
            110,
            False,
        )
        for block in range(4)
        for i in range(30)
    ]
    path = tmp_path / "truecpr_CprEventLog.xml"
    path.write_text(_cpr_event_log(compressions), encoding="utf-8")
    recording = Vitals()
    recording.add_defibrillator_recording(path)

    result = recording.make_cprdat_analysis()
    assert result["recording_info"]["serial_number"] == "TRUECPR001"
    assert len(result["chest_compression_analysis"]) == 4


def test_add_incomplete_defibrillator_lifepak15(lifepak_dir, tmp_path):
    shutil.copy(lifepak_dir / "LP15_Continuous.xml", tmp_path)
    with pytest.raises(
        FileNotFoundError, match="Error when Loading LIFEPAK Recording! Expected Files"
    ):
        Vitals().add_defibrillator_recording(tmp_path / "LP15_Continuous.xml")


def test_add_defibrillator_recording_bz2(vitabel_example_data_dir, zoll_vitals):
    """Single-file exports can be passed compressed with bzip2 (#233)."""
    compressed = vitabel_example_data_dir / "ZOLL_test_case.json.bz2"
    recording = Vitals()
    recording.add_defibrillator_recording(compressed)

    assert recording.get_channel_names() == zoll_vitals.get_channel_names()
    for channel in recording.channels:
        expected = zoll_vitals.get_channel(channel.name)
        assert channel.metadata == expected.metadata
        assert channel.get_data().time_index.equals(expected.get_data().time_index)
    assert recording.metadata["Recording_files_added"] == [str(compressed)]


@pytest.mark.parametrize(
    "name", ["case_Continuous.xml.bz2", "case_Lucas.xml.bz2", "case_ecg.txt.bz2"]
)
def test_add_defibrillator_recording_bz2_multi_file_export(tmp_path, name):
    """Exports of several files can't be read compressed: clear error."""
    import bz2

    path = tmp_path / name
    path.write_bytes(bz2.compress(b"<Report/>"))
    with pytest.raises(ValueError, match="only exports consisting of a single file"):
        Vitals().add_defibrillator_recording(path)


def test_add_zoll_json(zoll_vitals):
    cardio_recording = zoll_vitals
    assert sorted(cardio_recording.get_channel_names()) == [
        "capnography",
        "cc_depth",
        "cc_rate",
        "cc_release_velocity",
        "cpr_acceleration",
        "defibrillations_Current",
        "defibrillations_DefaultEnergy",
        "defibrillations_DeliveredEnergy",
        "defibrillations_Impedance",
        "defibrillations_Nr",
        "ecg_filtered",
        "ecg_pads",
        "etco2",
        "heart_rate",
        "impedance",
        "mean_inspired_co2",
        "nibp_dia",
        "nibp_map",
        "nibp_sys",
        "ppg",
        "respiratory_rate",
        "spo2",
        "temperature_1",
    ]
    assert all(not channel.is_empty() for channel in cardio_recording.channels)
    # the raw imported data is not kept around
    assert not hasattr(cardio_recording, "dats")


def test_read_zoll_csv_without_cpr_data(tmp_path):
    csv_path, xml_path = write_synthetic_zoll_csv_pair(tmp_path / "zoll_case")

    pat_dat, data = loading.read_zollcsv(csv_path, xml_path)

    assert "Pads" in data
    assert "CO2 mmHg, Waveform" in data
    assert "SpO2 %, Waveform" in data
    assert "CompDisp" not in data
    assert "CompRate" not in data
    assert "Displacement" not in data
    assert "CompDisp" not in pat_dat["Keys"]["Key"].values
    assert "CompRate" not in pat_dat["Keys"]["Key"].values
    assert "Displacement" not in pat_dat["Keys"]["Key"].values

    cardio_recording = Vitals()
    cardio_recording.add_defibrillator_recording(csv_path)
    assert sorted(cardio_recording.get_channel_names()) == [
        "capnography",
        "ecg_pads",
        "ppg",
    ]


def test_add_stryker_lucas(vitabel_test_data_dir):
    lifepak_dir = vitabel_test_data_dir
    file_path = lifepak_dir / "Lucas_file_Lucas.xml"
    lifepak_recording = Vitals()
    lifepak_recording.add_defibrillator_recording(file_path)
    assert lifepak_recording.channels


def test_add_defibrillator_recording_metadata_is_not_shared(
    vitabel_test_data_dir, tmp_path
):
    user_metadata = {"case": "test case"}
    lucas_recording = Vitals()
    lucas_recording.add_defibrillator_recording(
        vitabel_test_data_dir / "Lucas_file_Lucas.xml", metadata=user_metadata
    )
    assert user_metadata == {"case": "test case"}
    assert lucas_recording.channels[0].metadata == {
        "case": "test case",
        "Serial No": "0000X000",
        "source": "LUCAS3",
    }

    # loading another recording must not see metadata of the previous one
    csv_path, _ = write_synthetic_zoll_csv_pair(tmp_path / "zoll_case")
    zoll_recording = Vitals()
    zoll_recording.add_defibrillator_recording(csv_path)
    assert all("case" not in channel.metadata for channel in zoll_recording.channels)
    assert Vitals.add_defibrillator_recording.__defaults__ == (None,)


def test_add_empty_stryker_lucas(vitabel_test_data_dir):
    lifepak_recording = Vitals()
    lifepak_recording.add_defibrillator_recording(
        vitabel_test_data_dir / "empty_lucas_Lucas.xml"
    )
    assert not lifepak_recording.channels


def test_add_incomplete_stryker_lucas(vitabel_test_data_dir):
    lifepak_dir = vitabel_test_data_dir
    file_path = lifepak_dir / "incomplete_lucas_Lucas.xml"
    with pytest.raises(
        FileNotFoundError, match="Error when Loading LUCAS Recording! Expected Files"
    ):
        lifepak_recording = Vitals()
        lifepak_recording.add_defibrillator_recording(file_path)


def test_add_vital_db_recording(vitabel_test_data_dir):
    recording_path = vitabel_test_data_dir / "vital_file.vit"
    cardio_object = Vitals()
    cardio_object.add_vital_db_recording(recording_path)
    assert cardio_object.channels


@pytest.mark.skipif(
    sys.platform == "win32", reason="time zone set via the TZ environment variable"
)
@pytest.mark.parametrize("time_zone", ["UTC", "Asia/Seoul", "America/New_York"])
def test_vital_db_recording_is_independent_of_local_time_zone(
    vitabel_test_data_dir, time_zone
):
    # the recording start is given in the local time of the recording site
    # (stored in the file), not in the local time of the loading machine
    code = (
        "from vitabel import Vitals; v = Vitals(); "
        f"v.add_vital_db_recording({str(vitabel_test_data_dir / 'vital_file.vit')!r}); "
        "print(v.channels[0].time_start)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=os.environ | {"TZ": time_zone},
    )
    assert result.stdout.strip() == "2023-01-11 13:10:37.540275"


def test_add_vital_db_recording_label_attachment(tmp_path):
    path = write_synthetic_vital_file(tmp_path / "synthetic.vit")
    recording = Vitals()
    recording.add_vital_db_recording(path)

    labels_by_channel = {
        channel.name: [label.name for label in channel.labels]
        for channel in recording.channels
    }
    assert labels_by_channel == {
        "PLETH": [],
        "PUMP2_RATE": ["UNIT", "DRUG"],
        "PUMP2_CONC": ["DRUG"],
        "PUMP2_PRES": ["DRUG"],
    }
    assert [label.name for label in recording.data.global_labels] == [
        "EVENT",
        "SOME_NOTE",
    ]
    unit_label = recording.get_channel("PUMP2_RATE").labels[0]
    assert unit_label.anchored_channel.name == "PUMP2_RATE"
    assert list(unit_label.text_data) == ["ml/h"]
    # the same label object is attached to all three pump channels
    drug_labels = {
        id(label)
        for channel in recording.channels
        for label in channel.labels
        if label.name == "DRUG"
    }
    assert len(drug_labels) == 1
    event_label = recording.get_label("EVENT")
    assert list(event_label.text_data) == ["start", "stop"]
    assert event_label.time_start == pd.Timestamp("2023-01-11 13:10:37.5")
    assert recording.get_channel("PLETH").time_start == pd.Timestamp(
        "2023-01-11 13:10:37.5"
    )


def test_add_unreadable_file(vitabel_test_data_dir):
    recording_path = vitabel_test_data_dir / "test_stylesheet_demo_plot.png"
    cardio_object = Vitals()
    cardio_object.add_defibrillator_recording(recording_path)
    assert not cardio_object.channels


def test_add_nonexistent_file(vitabel_test_data_dir):
    recording_path = vitabel_test_data_dir / "nonexistent.png"
    cardio_object = Vitals()
    with pytest.raises(
        FileNotFoundError, match="File not found in directory. Check path!"
    ):
        cardio_object.add_defibrillator_recording(recording_path)


def test_add_edfplus(edf_sample_path):
    case = Vitals()
    case.add_edfplus(edf_sample_path)
    assert len(case.channels) == 11
    assert len(case.labels) == 1


def test_add_edfplus_interval_annotations(tmp_path):
    f_path = tmp_path / "interval_annotations.edf"
    write_test_edfplus(f_path)

    case = Vitals()
    case.add_edfplus(f_path)

    artifact_label = case.get_label("EDF+ Interval: artifact")
    noise_label = case.get_label("EDF+ Interval: noise")

    assert isinstance(artifact_label, IntervalLabel)
    assert isinstance(noise_label, IntervalLabel)

    np.testing.assert_array_equal(
        artifact_label.intervals,
        np.array(
            [
                [
                    np.datetime64("2024-01-01T12:00:01.000000000"),
                    np.datetime64("2024-01-01T12:00:03.500000000"),
                ],
                [
                    np.datetime64("2024-01-01T12:00:05.000000000"),
                    np.datetime64("2024-01-01T12:00:06.000000000"),
                ],
            ],
            dtype="datetime64[ns]",
        ),
    )
    np.testing.assert_array_equal(
        artifact_label.text_data,
        np.array(["artifact", "artifact"], dtype=object),
    )
    assert artifact_label.metadata["annotation_type"] == "interval"
    assert artifact_label.metadata["durations"] == [2.5, 1.0]

    np.testing.assert_array_equal(
        noise_label.intervals,
        np.array(
            [
                [
                    np.datetime64("2024-01-01T12:00:08.000000000"),
                    np.datetime64("2024-01-01T12:00:08.500000000"),
                ]
            ],
            dtype="datetime64[ns]",
        ),
    )
    np.testing.assert_array_equal(
        noise_label.text_data,
        np.array(["noise"], dtype=object),
    )


def test_add_data_from_dict():
    data_dct = {
        "timestamp": [
            pd.Timestamp(2022, 11, 24, 1, 0, 0),
            pd.Timestamp(2022, 11, 24, 1, 0, 1),
        ],
        "data": [0, 0],
    }
    dct = {"channel_1": data_dct}
    cardio_object = Vitals()
    cardio_object.add_data_from_dict(dct)
    cardio_object.add_data_from_dict(dct, datatype="label")
    assert cardio_object.channels


def test_add_data_from_incorrect_dict():
    data_dct = {
        "wrong_time_name": [
            pd.Timestamp(2022, 11, 24, 1, 0, 0),
            pd.Timestamp(2022, 11, 24, 1, 0, 1),
        ],
        "data": [0, 0],
    }
    dct1 = {"channel_1": data_dct}
    with pytest.raises(
        ValueError, match="The dictionary must contain a 'timestamp' and a 'data' key "
    ):
        cardio_object = Vitals()
        cardio_object.add_data_from_dict(dct1)
    data_dct = {
        "timestamp": [
            pd.Timestamp(2022, 11, 24, 1, 0, 0),
            pd.Timestamp(2022, 11, 24, 1, 0, 1),
        ],
        "wrong_data_name": [0, 0],
    }
    dct2 = {"channel_2": data_dct}
    with pytest.raises(
        ValueError, match="The dictionary must contain a 'timestamp' and a 'data' key "
    ):
        cardio_object = Vitals()
        cardio_object.add_data_from_dict(dct2)

    dct3 = {"channel_3": [1, 1, 1]}
    with pytest.raises(ValueError, match="Source must be a dictionary of the form "):
        cardio_object = Vitals()
        cardio_object.add_data_from_dict(dct3)


def test_add_data_from_incorrect_DataFrame():
    df = pd.DataFrame.from_dict(
        {
            "timestamp": [
                pd.Timestamp(2022, 11, 24, 1, 0, 0),
                pd.Timestamp(2022, 11, 24, 1, 0, 1),
            ],
            "data": [0, 0],
            "strings": ["a", "b"],
        }
    )
    df.set_index("strings", inplace=True)
    cardio_object = Vitals()
    with pytest.raises(
        ValueError,
        match="The DataFrame needs to have a datetime or a numeric index, which describes the time of the timeseries.",
    ):
        cardio_object.add_data_from_DataFrame(df)
    with pytest.raises(
        ValueError,
        match="The DataFrame needs to have a datetime or a numeric index, which describes the time of the timeseries.",
    ):
        cardio_object.add_data_from_DataFrame(df, datatype="label")


def test_add_data_from_DataFrame_relative_time():
    df = pd.DataFrame(
        data={
            "random data 1": np.random.random(100),
            "random data 2": np.random.random(100),
        },
        index=pd.timedelta_range(start="42s", end="1h30m", periods=100),
    )
    vitals_case = Vitals()
    vitals_case.add_data_from_DataFrame(df, datatype="channel")
    assert len(vitals_case.channels) == 2
    assert vitals_case.data.is_time_relative()


def test_add_label_data_from_DataFrame():
    df = pd.DataFrame.from_dict(
        {
            "timestamp": [
                pd.Timestamp(2022, 11, 24, 1, 0, 0),
                pd.Timestamp(2022, 11, 24, 1, 0, 1),
            ],
            "data": [0, 0],
        }
    )
    df.set_index("timestamp", inplace=True)
    cardio_object = Vitals()
    cardio_object.add_data_from_DataFrame(df, datatype="label")
    assert cardio_object.labels


def test_add_csv_data(vitabel_example_data_dir):
    recording_path = vitabel_example_data_dir / "capno.csv.bz2"
    cardio_object = Vitals()
    cardio_object.add_data_from_csv(
        recording_path,
        time_start=pd.Timestamp(1970, 1, 1, 0, 0, 0),
        time_unit="ms",
        metadata={"source": "volucapno"},
        index_col="Timestamp",
    )
    assert cardio_object.channels


def test_add_channel():
    cha = Channel(
        "Channel1",
        [
            "2020-04-13 02:48:16.666000",
            "2020-04-13 02:50:34.445000",
            "2020-04-13 02:56:57.449000",
        ],
        np.array([1, 2, 3]),
    )
    cardio_object = Vitals()
    cardio_object.add_channel(cha)
    assert "Channel1" in cardio_object.get_channel_names()


def test_remove_channel():
    cha = Channel(
        "Channel1",
        [
            "2020-04-13 02:48:16.666000",
            "2020-04-13 02:50:34.445000",
            "2020-04-13 02:56:57.449000",
        ],
        np.array([1, 2, 3]),
    )
    cardio_object = Vitals()
    cardio_object.add_channel(cha)
    cardio_object.remove_channel(channel=cha)
    assert "Channel1" not in cardio_object.get_channel_names()


def test_add_global_label():
    cha = Label(
        "Label1",
        [
            "2020-04-13 02:48:16.666000",
            "2020-04-13 02:50:34.445000",
            "2020-04-13 02:56:57.449000",
        ],
        np.array([1, 2, 3]),
    )
    cardio_object = Vitals()
    cardio_object.add_global_label(cha)
    assert "Label1" in cardio_object.get_label_names()


def test_remove_global_label():
    cha = Label(
        "Label1",
        [
            "2020-04-13 02:48:16.666000",
            "2020-04-13 02:50:34.445000",
            "2020-04-13 02:56:57.449000",
        ],
        np.array([1, 2, 3]),
    )
    cardio_object = Vitals()
    cardio_object.add_global_label(cha)
    cardio_object.remove_label(label=cha)
    assert "Label1" not in cardio_object.get_label_names()


def test_get_channels():
    cha = Channel(
        "Channel1",
        [
            "2020-04-13 02:48:16.666000",
            "2020-04-13 02:50:34.445000",
            "2020-04-13 02:56:57.449000",
        ],
        np.array([1, 2, 3]),
    )
    cardio_object = Vitals()
    cardio_object.add_channel(cha)
    cha2 = cardio_object.get_channels("Channel1")[0]
    assert cha == cha2


def test_get_labels():
    cha = Label(
        "Label1",
        [
            "2020-04-13 02:48:16.666000",
            "2020-04-13 02:50:34.445000",
            "2020-04-13 02:56:57.449000",
        ],
        np.array([1, 2, 3]),
    )
    cardio_object = Vitals()
    cardio_object.add_global_label(cha)
    cha2 = cardio_object.get_labels("Label1")[0]
    assert cha == cha2


def test_get_channel():
    cha = Channel(
        "Channel1",
        [
            "2020-04-13 02:48:16.666000",
            "2020-04-13 02:50:34.445000",
            "2020-04-13 02:56:57.449000",
        ],
        np.array([1, 2, 3]),
    )
    cardio_object = Vitals()
    cardio_object.add_channel(cha)
    cha2 = cardio_object.get_channel("Channel1")
    assert cha == cha2


def test_get_label():
    cha = Label(
        "Label1",
        [
            "2020-04-13 02:48:16.666000",
            "2020-04-13 02:50:34.445000",
            "2020-04-13 02:56:57.449000",
        ],
        np.array([1, 2, 3]),
    )
    cardio_object = Vitals()
    cardio_object.add_global_label(cha)
    cha2 = cardio_object.get_label("Label1")
    assert cha == cha2


def test_get_data_names():
    cha = Channel(
        "Channel1",
        [
            "2020-04-13 02:48:16.666000",
            "2020-04-13 02:50:34.445000",
            "2020-04-13 02:56:57.449000",
        ],
        np.array([1, 2, 3]),
    )
    lab = Label(
        "Label1",
        [
            "2020-04-13 02:48:16.666000",
            "2020-04-13 02:50:34.445000",
            "2020-04-13 02:56:57.449000",
        ],
        np.array([1, 2, 3]),
    )
    cardio_object = Vitals()
    cardio_object.add_channel(cha)
    cardio_object.add_global_label(lab)
    assert cardio_object.get_channel_or_label_names() == ["Channel1", "Label1"]
    assert cardio_object.keys() == ["Channel1", "Label1"]


def test_get_label_infos():
    vital_case = Vitals()
    info_df = vital_case.get_label_infos()
    assert len(info_df) == 0
    assert list(info_df.columns) == []

    lab = Label(
        "exam",
        ["2020-04-04 10:10:00", "2020-04-04 10:30:00", "2020-04-04 10:50:00"],
        metadata={"Lecture": "Discrete Mathematics"},
    )
    vital_case.add_global_label(lab)
    info_df = vital_case.get_label_infos()
    assert len(info_df) == 1
    assert "Lecture" in info_df.columns
    assert info_df["Length"][0] == 3
    assert repr(info_df["Last Entry"][0]) == "Timestamp('2020-04-04 10:50:00')"


def test_rec_start():
    cha = Channel(
        "Channel1",
        [
            "2020-04-13 02:48:16.666000",
            "2020-04-13 02:50:34.445000",
            "2020-04-13 02:56:57.449000",
        ],
        np.array([1, 2, 3]),
    )
    cha2 = Channel(
        "Channel2",
        [
            "2020-01-01 00:00:01.000000",
            "2020-04-13 02:50:34.445000",
            "2020-04-13 02:56:57.449000",
        ],
        np.array([1, 2, 3]),
    )
    cardio_object = Vitals()
    cardio_object.add_channel(cha)
    cardio_object.add_channel(cha2)
    t_start = cardio_object.rec_start()
    assert t_start == pd.Timestamp("2020-01-01 00:00:01.000000")


def test_rec_start_and_stop_ignore_empty_channels():
    start = pd.Timestamp("2020-01-01")
    recording = Vitals()
    recording.add_channel(
        Channel("signal", start + pd.to_timedelta([1, 5], "s"), [1, 2])
    )
    recording.add_channel(Channel("empty", [], []))
    assert recording.rec_start() == start + pd.Timedelta(1, "s")
    assert recording.rec_stop() == start + pd.Timedelta(5, "s")

    relative = Vitals()
    relative.add_channel(Channel("signal", [1.0, 5.0], [1, 2]))
    assert relative.rec_start() == pd.Timedelta(1, "s")
    assert relative.rec_stop() == pd.Timedelta(5, "s")


def test_get_channel_info():
    cha = Channel(
        "Channel1",
        [
            "2020-04-13 02:48:16.666000",
            "2020-04-13 02:50:34.445000",
            "2020-04-13 02:56:57.449000",
        ],
        np.array([1, 2, 3]),
        metadata={"Test": "1"},
    )
    cha2 = Channel(
        "Channel2",
        [
            "2020-01-01 00:00:01.000000",
            "2020-04-13 02:50:34.445000",
            "2020-04-13 02:56:57.449000",
        ],
        np.array([1, 2, 3]),
    )
    cardio_object = Vitals()
    cardio_object.add_channel(cha)
    cardio_object.add_channel(cha2)
    info_dict = cardio_object.get_channel_infos()
    assert isinstance(info_dict, pd.DataFrame)
    assert "Channel2" in np.asarray(info_dict["Name"])
    assert "Test" in info_dict.columns
    assert 1 in info_dict["Test"]


def test_get_label_info():
    cha = Label(
        "Label1",
        [
            "2020-04-13 02:48:16.666000",
            "2020-04-13 02:50:34.445000",
            "2020-04-13 02:56:57.449000",
        ],
        np.array([1, 2, 3]),
        metadata={"Test": "1"},
    )
    cha2 = Label(
        "Label2",
        [
            "2020-01-01 00:00:01.000000",
            "2020-04-13 02:50:34.445000",
            "2020-04-13 02:56:57.449000",
        ],
        np.array([1, 2, 3]),
    )
    cardio_object = Vitals()
    cardio_object.add_channel(cha)
    cardio_object.add_channel(cha2)
    info_dict = cardio_object.get_channel_infos()
    assert isinstance(info_dict, pd.DataFrame)
    assert "Label2" in np.asarray(info_dict["Name"])
    assert "Test" in info_dict.columns
    assert 1 in info_dict["Test"]


def test_truncate():
    cha = Channel(
        "Channel1",
        [
            "2020-04-13 02:48:00",
            "2020-04-13 02:50:00",
            "2020-04-13 02:56:00",
            "2020-04-13 02:58:00",
        ],
        np.array([1, 2, 3, 4]),
    )
    _ = Label(
        "local label",
        ["2020-04-13 02:40:00", "2020-04-13 02:50:35"],
        [0, 1],
        anchored_channel=cha,
    )
    lab = IntervalLabel(
        name="global label",
        time_index=[
            "2020-04-13 01:00:00",
            "2020-04-13 2:00:00",
            "2020-04-13 02:50:00",
            "2020-04-13 02:55:00",
            "2020-04-13 02:56:00",
            "2020-04-13 03:00:00",
        ],
        text_data=["one", "two", "three"],
    )
    case = Vitals()
    case.add_channel(cha)
    case.add_global_label(lab)
    truncated_case = case.truncate("2020-04-13 02:49:30", "2020-04-13 02:57:00")
    assert len(truncated_case.channels[0]) == 2
    channel_data = truncated_case.channels[0].get_data()
    assert np.all(pd.Timestamp("2020-04-13 02:49:30") <= channel_data.time_index)
    assert np.all(pd.Timestamp("2020-04-13 02:57:00") >= channel_data.time_index)
    assert len(truncated_case.labels) == 2
    local_label = truncated_case.get_label("local label")
    assert len(local_label) == 1
    global_label = truncated_case.get_label("global label")
    assert len(global_label) == 2
    np.testing.assert_equal(global_label.text_data, ["two", "three"])
    np.testing.assert_equal(
        global_label.intervals[-1],
        pd.DatetimeIndex(["2020-04-13 02:56:00", "2020-04-13 03:00:00"]),
    )


def test_filter_by_intervallabel_channel():
    cha = Channel(
        "Channel1",
        [
            "2020-04-13 02:48:00",
            "2020-04-13 02:50:00",
            "2020-04-13 02:56:00",
            "2020-04-13 02:58:00",
        ],
        np.array([1, 2, 3, 4]),
    )
    lab = IntervalLabel(
        name="filter label",
        time_index=[
            "2020-04-13 02:49:00",
            "2020-04-13 02:55:00",
            "2020-04-13 02:57:00",
            "2020-04-13 03:00:00",
        ],
        text_data=["one", "two"],
        anchored_channel=cha,
    )
    case = Vitals()
    case.add_channel(cha)
    filtered_channel = case.filter_by_intervallabel(cha, filter_by=lab)
    data = filtered_channel.get_data()
    assert len(data.time_index) == 2
    assert np.all(pd.Timestamp("2020-04-13 02:49:00") <= data.time_index)
    assert np.all(pd.Timestamp("2020-04-13 03:00:00") >= data.time_index)


def test_filter_by_intervallabel_intervals():
    case_intervals = IntervalLabel(
        name="case intervals",
        time_index=[
            "2020-04-13 02:48:00",
            "2020-04-13 02:50:00",
            "2020-04-13 02:56:00",
            "2020-04-13 02:58:00",
            "2020-04-13 03:00:00",
            "2020-04-13 03:02:00",
        ],
        data=[10, 20, 30],
        text_data=["a", "b", "c"],
    )
    filter_intervals = IntervalLabel(
        name="filter intervals",
        time_index=[
            "2020-04-13 02:49:00",
            "2020-04-13 02:55:00",
            "2020-04-13 03:00:00",
            "2020-04-13 03:03:00",
        ],
    )
    case = Vitals()
    case.add_global_label(case_intervals)
    filtered_intervals_overlap = case.filter_by_intervallabel(
        case_intervals, filter_by=filter_intervals
    )
    assert len(filtered_intervals_overlap) == 2
    data = filtered_intervals_overlap.get_data()
    np.testing.assert_equal(
        data.time_index,
        pd.DatetimeIndex(
            [
                "2020-04-13 02:48:00",
                "2020-04-13 02:50:00",
                "2020-04-13 03:00:00",
                "2020-04-13 03:02:00",
            ]
        )
        .to_numpy()
        .reshape(-1, 2),
    )
    assert list(data.data) == [10, 30]
    assert list(data.text_data) == ["a", "c"]

    filtered_intervals_covered = case.filter_by_intervallabel(
        case_intervals,
        filter_by=filter_intervals,
        full_cover=True,
    )
    assert len(filtered_intervals_covered) == 1
    data = filtered_intervals_covered.get_data()
    np.testing.assert_equal(
        data.time_index,
        pd.DatetimeIndex(
            [
                "2020-04-13 03:00:00",
                "2020-04-13 03:02:00",
            ]
        )
        .to_numpy()
        .reshape(-1, 2),
    )
    assert list(data.data) == [30]
    assert list(data.text_data) == ["c"]

    filtered_intervals_empty = case.filter_by_intervallabel(
        case_intervals,
        filter_by=filter_intervals,
        full_cover=True,
        start_inclusive=False,
    )
    assert len(filtered_intervals_empty) == 0
    data = filtered_intervals_empty.get_data()
    assert len(data.time_index) == 0
    assert len(data.data) == 0
    assert len(data.text_data) == 0


def test_saving_and_loading(tmpdir):
    cha = Channel(
        "Channel1",
        [
            "2020-04-13 02:48:16.666000",
            "2020-04-13 02:50:34.445000",
            "2020-04-13 02:56:57.449000",
        ],
        np.array([1, 2, 3]),
    )
    lab = Label(
        "Label1",
        [
            "2020-04-13 02:48:16.666000",
            "2020-04-13 02:50:34.445000",
            "2020-04-13 02:56:57.449000",
        ],
        np.array([1, 2, 3]),
        metadata={"test": "testtext"},
    )
    cardio_object = Vitals()
    cardio_object.add_channel(cha)
    cardio_object.add_global_label(lab)
    filepath = tmpdir / "testdata.json"
    cardio_object.save_data(filepath)

    cardio_object2 = Vitals()
    cardio_object2.load_data(filepath)
    assert cardio_object.data == cardio_object2.data
    assert "vitabel version" in cardio_object2.metadata
    assert cardio_object2.metadata["vitabel version"] == __version__


def test_saving_and_loading_with_offset(tmpdir):
    channel = Channel(
        "Channel1",
        [
            "2020-04-13 02:48:00",
            "2020-04-13 02:50:00",
            "2020-04-13 02:56:00",
        ],
        np.array([1, 2, 3]),
    )
    channel.shift_time_index(pd.Timedelta("1 hour"))
    assert channel.time_start == pd.Timestamp(2020, 4, 13, 2, 48, 0)
    assert channel.offset == pd.Timedelta("1 hour")
    assert channel.get_data().time_index[0] == pd.Timestamp(2020, 4, 13, 3, 48, 0)
    vital_case = Vitals()
    vital_case.add_channel(channel)
    filepath = tmpdir / "testdata.json"
    vital_case.save_data(filepath)

    loaded_case = Vitals()
    loaded_case.load_data(filepath)
    loaded_channel = loaded_case.get_channel("Channel1")
    assert loaded_channel.time_start == pd.Timestamp(2020, 4, 13, 2, 48, 0)
    assert loaded_channel.offset == pd.Timedelta("1 hour")
    assert loaded_channel.get_data().time_index[0] == pd.Timestamp(
        2020, 4, 13, 3, 48, 0
    )
    assert vital_case.data == loaded_case.data


def _recording_for_hash_check(case: str, test_data_dir) -> Vitals:
    recording = Vitals()
    if case == "vitaldb":
        recording.add_vital_db_recording(test_data_dir / "vital_file.vit")
        return recording
    channel = Channel(
        case,
        time_index=np.arange(1000) / 250,
        data=np.random.default_rng(1).normal(size=1000),
        time_start=pd.Timestamp("2024-01-01 10:00:00.123456")
        if case == "absolute"
        else None,
    )
    recording.add_channel(channel)
    if case == "relative_with_offset":
        channel.offset = 1.2345
    return recording


def _saved_content(recording: Vitals) -> str:
    """Everything about the channels and labels of a recording that
    ``save_data`` stores (time and data values, offsets, metadata, plot
    styles, label attachments, ...), as JSON (where NaN equals NaN)."""
    summary = summarize_vitals(recording)
    return json.dumps(
        {key: summary[key] for key in ("channels", "global_labels")},
        indent=1,
        sort_keys=True,
    )


@pytest.mark.parametrize("case", ["absolute", "relative", "vitaldb"])
def test_save_load_round_trip(vitabel_test_data_dir, tmp_path, case, caplog):
    if case == "vitaldb":
        recording = Vitals()
        recording.add_vital_db_recording(vitabel_test_data_dir / "vital_file.vit")
        recording.channels[0].shift_time_index(pd.Timedelta(seconds=1.5))
    else:
        recording = build_saveable_recording(absolute=case == "absolute")
    path = tmp_path / "recording.json"
    recording.save_data(path)

    loaded = Vitals()
    with caplog.at_level(logging.WARNING, logger="vitabel"):
        loaded.load_data(path)
    assert caplog.text == ""
    assert _saved_content(loaded) == _saved_content(recording)
    assert loaded.metadata["vitabel version"] == __version__


@pytest.mark.parametrize("kind", ["absolute", "relative"])
def test_load_file_saved_with_v0_1_1(vitabel_test_data_dir, kind, caplog, monkeypatch):
    """Files saved with older versions remain loadable. The files were saved
    by vitabel 0.1.1 from ``build_saveable_recording``."""
    import vitabel

    monkeypatch.setattr(vitabel, "__version__", "99.0.0")  # any newer version
    loaded = Vitals()
    with caplog.at_level(logging.WARNING, logger="vitabel"):
        loaded.load_data(
            vitabel_test_data_dir / "saved" / f"recording_v0.1.1_{kind}.json"
        )
    assert _saved_content(loaded) == _saved_content(
        build_saveable_recording(absolute=kind == "absolute")
    )
    assert loaded.metadata["vitabel version"] == "0.1.1"
    # the version difference is reported; the old hash format is not checked
    assert "version used to save the data is 0.1.1" in caplog.text
    assert "does not match the hash" not in caplog.text


@pytest.mark.parametrize("case", ["absolute", "relative_with_offset", "vitaldb"])
def test_load_data_hash_check_round_trip(vitabel_test_data_dir, tmp_path, case, caplog):
    path = tmp_path / "recording.json"
    _recording_for_hash_check(case, vitabel_test_data_dir).save_data(path)
    with caplog.at_level(logging.WARNING, logger="vitabel"):
        Vitals().load_data(path)
    assert "does not match the hash" not in caplog.text


@pytest.mark.parametrize("absolute", [True, False])
def test_save_load_round_trip_keeps_nanoseconds(tmp_path, caplog, absolute):
    """Times are saved as floats in the time unit; loading must give the same
    nanoseconds (not truncate them), also after a clock drift correction."""
    start = pd.Timestamp("2024-01-01 10:00:00")
    rng = np.random.default_rng(0)
    jitter = pd.to_timedelta(rng.integers(0, 1000, 3601), unit="ns")
    times = pd.timedelta_range(0, periods=3601, freq="1s") + jitter
    channel = Channel(
        "hr", start + times if absolute else times, data=np.arange(3601.0)
    )
    channel.attach_label(
        Label(
            "events", time_index=(start if absolute else pd.Timedelta(0)) + times[::100]
        )
    )
    anchor = start if absolute else pd.Timedelta(0)
    drifted = channel.correct_clock_drift(
        anchor, anchor + pd.Timedelta("1h"), drift=pd.Timedelta("3s")
    )
    recording = Vitals()
    recording.add_channel(channel)
    drifted.name = "hr_drift_corrected"
    recording.add_channel(drifted)
    path = tmp_path / "recording.json"
    recording.save_data(path)

    loaded = Vitals()
    with caplog.at_level(logging.WARNING, logger="vitabel"):
        loaded.load_data(path)
    assert "does not match the hash" not in caplog.text
    for original in recording.channels:
        restored = loaded.get_channel(original.name)
        np.testing.assert_array_equal(restored.time_index, original.time_index)
        for label, restored_label in zip(original.labels, restored.labels):
            np.testing.assert_array_equal(restored_label.time_index, label.time_index)


@pytest.mark.parametrize("time_unit", ["s", "ms", "min"])
def test_numeric_time_index_is_rounded_to_nanoseconds(time_unit):
    """Numeric times are rounded to the nearest nanosecond, so that
    ``numeric_time`` and the constructor are inverse to each other."""
    rng = np.random.default_rng(1)
    nanoseconds = rng.integers(0, 10 * 86400 * 10**9, 10000)
    time_index = pd.to_timedelta(nanoseconds, unit="ns")
    numeric = np.asarray(time_index / pd.Timedelta(1, unit=time_unit))

    channel = Channel("x", numeric, time_unit=time_unit)
    np.testing.assert_array_equal(channel.time_index.asi8, nanoseconds)
    channel = Channel("x", [0.0, 1.0], time_unit=time_unit, offset=numeric[1])
    assert channel.offset.value == nanoseconds[1]


def test_load_data_warns_about_replacing_data(tmp_path, caplog):
    """load_data replaces the data of the Vitals object; if there is any, a
    warning says so (#114)."""
    saved = Vitals()
    saved.add_channel(Channel("saved", [0.0, 1.0], data=[1.0, 2.0]))
    path = tmp_path / "recording.json"
    saved.save_data(path)

    empty = Vitals()
    with caplog.at_level(logging.WARNING, logger="vitabel"):
        empty.load_data(path)
    assert "replaces" not in caplog.text

    recording = Vitals()
    recording.add_channel(Channel("existing", [0.0, 1.0], data=[3.0, 4.0]))
    recording.add_global_label(Label("note", time_index=[0.5]))
    with caplog.at_level(logging.WARNING, logger="vitabel"):
        recording.load_data(path)
    assert "replaces the 1 channel(s) and 1 label(s)" in caplog.text
    assert recording.get_channel_names() == ["saved"]
    assert recording.labels == []


def test_load_data_hash_check_round_trip_with_array_metadata(tmp_path, caplog):
    # array-like metadata is saved as plain JSON and hashed in the same way
    metadata = {
        "array": np.arange(3),
        "large_integers": np.array([2**53, 2**53 + 1]),
        "timedeltas": pd.timedelta_range("1ns", periods=2, freq="ns"),
        "timestamps": pd.date_range(
            "2024-01-01 12:00:00.123456789", periods=2, freq="s", tz="Europe/Vienna"
        ),
        "serial": np.int64(2**53 + 1),
    }
    expected_metadata = {
        "array": [0, 1, 2],
        "large_integers": [2**53, 2**53 + 1],
        "timedeltas": ["0 days 00:00:00.000000001", "0 days 00:00:00.000000002"],
        "timestamps": [
            "2024-01-01 12:00:00.123456789+01:00",
            "2024-01-01 12:00:01.123456789+01:00",
        ],
        "serial": 2**53 + 1,
    }
    recording = Vitals()
    channel = Channel("signal", [0.0, 1.0], data=[1.0, 2.0], metadata=metadata)
    recording.add_channel(channel)
    path = tmp_path / "recording.json"
    recording.save_data(path)

    loaded = Vitals()
    with caplog.at_level(logging.WARNING, logger="vitabel"):
        loaded.load_data(path)
    assert "does not match the hash" not in caplog.text
    loaded_channel = loaded.get_channel("signal")
    assert loaded_channel.metadata == expected_metadata
    assert loaded_channel.data_hash() == channel.data_hash()


def test_load_data_hash_check_detects_modified_data(
    vitabel_test_data_dir, tmp_path, caplog
):
    recording = _recording_for_hash_check("absolute", vitabel_test_data_dir)
    path = tmp_path / "recording.json"
    recording.save_data(path)
    content = json.loads(path.read_text())
    channel_data = decompress_array(content["data"]["channels"][0]["data"])
    channel_data[0] += 1
    content["data"]["channels"][0]["data"] = compress_array(channel_data)
    path.write_text(json.dumps(content))

    with caplog.at_level(logging.WARNING, logger="vitabel"):
        Vitals().load_data(path)
    assert "does not match the hash" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="vitabel"):
        Vitals().load_data(path, check_channel_hash=False)
    assert "does not match the hash" not in caplog.text


@pytest.mark.parametrize("variant", ["without_hash", "older_hash_version"])
def test_load_data_skips_unverifiable_hashes(
    vitabel_test_data_dir, tmp_path, caplog, variant
):
    recording = _recording_for_hash_check("absolute", vitabel_test_data_dir)
    path = tmp_path / "recording.json"
    recording.save_data(path)
    content = json.loads(path.read_text())
    if variant == "without_hash":
        del content["hash"]
    else:
        # saved before the hash version was introduced: not comparable
        del content["hash_version"]
        content["hash"] = "0" * 64
    path.write_text(json.dumps(content))

    loaded = Vitals()
    with caplog.at_level(logging.WARNING, logger="vitabel"):
        loaded.load_data(path)
    assert "does not match the hash" not in caplog.text
    assert loaded.get_channel_names() == ["absolute"]


def test_create_shock_information_DataFrame():
    shock_energie = Channel(
        "defibrillations_default_energy",
        [
            "2020-04-13 02:48:16.666000",
            "2020-04-13 02:50:34.445000",
            "2020-04-13 02:56:57.449000",
        ],
        np.array([175.9, 174.8, 174.0]),
    )
    shock_impedance = Channel(
        "defibrillations_impedance",
        [
            "2020-04-13 02:48:16.666000",
            "2020-04-13 02:50:34.445000",
            "2020-04-13 02:56:57.449000",
        ],
        np.array([69.1, 68.9, 70.3]),
    )
    cardio_object = Vitals()
    cardio_object.channels.append(shock_energie)
    cardio_object.channels.append(shock_impedance)
    shocks = cardio_object.shocks()
    assert isinstance(shocks, pd.DataFrame)
    assert isinstance(shocks.index, pd.DatetimeIndex)
    assert "default_energy" in shocks.columns
    assert "impedance" in shocks.columns


@pytest.mark.golden
def test_etco2_and_ventilation_detection(vitabel_test_data_dir):
    co_df = pd.read_csv(
        vitabel_test_data_dir / "sample_signals" / "Capnography.csv.bz2"
    )
    t = np.asarray(co_df["Time / s"])
    data = np.asarray(co_df["CO2 mmHg, Waveform"])
    data = data[t > 2855]
    t = t[t > 2855]
    cardio_object = Vitals()
    co2_channel = Channel(
        "capnography", t, data, time_start=pd.Timestamp(2024, 1, 1, 0, 0, 0)
    )
    cardio_object.add_channel(co2_channel)
    cardio_object.compute_etco2_and_ventilations(mode="threshold")
    vent_dict = cardio_object.get_label("ventilations_from_capnography").to_dict()
    etCO2_dict = cardio_object.get_label("etco2_from_capnography").to_dict()

    assert cardio_object.labels
    assert "ventilations_from_capnography" in cardio_object.get_label_names()
    assert "etco2_from_capnography" in cardio_object.get_label_names()

    np.testing.assert_allclose(
        vent_dict["time_index"][:10],
        [0.0, 1.504, 3.752, 16.2, 24.408, 26.776, 31.192, 33.504, 37.264, 41.808],
    )
    np.testing.assert_allclose(
        etCO2_dict["time_index"][:10],
        [0.0, 1.496, 11.408, 16.144, 24.4, 26.728, 32.584, 35.568, 39.912, 44.24],
    )
    np.testing.assert_allclose(
        etCO2_dict["data"][:10],
        [
            22.06545738,
            22.03992386,
            24.04979742,
            15.04962875,
            23.09704632,
            11.72470137,
            16.67250414,
            29.04956834,
            28.05089976,
            25.04570468,
        ],
    )

    assert_matches_golden(
        "analysis_etco2_capnography_absolute_threshold_mode",
        [summarize_series(label) for label in cardio_object.labels],
        mode="values",
    )


@pytest.mark.golden
def test_etco2_and_ventilation_detection_relative_time(vitabel_test_data_dir):
    file_path = vitabel_test_data_dir / "sample_signals" / "Capnography.csv.bz2"
    co_df = pd.read_csv(file_path)
    t = co_df["Time / s"]
    data = co_df["CO2 mmHg, Waveform"]
    cardio_object = Vitals()
    co2_channel = Channel("capnography", t, data)
    cardio_object.channels.append(co2_channel)
    cardio_object.compute_etco2_and_ventilations()
    assert cardio_object.labels
    assert "ventilations_from_capnography" in cardio_object.get_label_names()
    assert "etco2_from_capnography" in cardio_object.get_label_names()

    assert_matches_golden(
        "analysis_etco2_capnography_relative_default",
        [summarize_series(label) for label in cardio_object.labels],
        mode="values",
    )


@pytest.mark.golden
def test_cycle_duration_analysis_absolute(vitabel_test_data_dir):
    len_pause_range = [0, 10, 10, 5, 1]
    n_compressions_range = np.asarray([30, 20, 2, 20, 20])
    compressions = np.array([0])
    dt = 0.6
    for n_compressions, len_pause in zip(n_compressions_range, len_pause_range):
        new_compressions = np.linspace(
            compressions[-1] + len_pause,
            compressions[-1] + len_pause + n_compressions * dt,
            n_compressions,
        )
        compressions = np.append(compressions, new_compressions)

    cardio_object = Vitals()
    CC_channel = Channel(
        "cc", compressions, time_start=pd.Timestamp(2024, 1, 1, 0, 0, 0)
    )
    cardio_object.channels.append(CC_channel)
    cardio_object.cycle_duration_analysis()

    cc_periods = cardio_object.get_label("cc_periods").to_dict()["time_index"]

    with open(vitabel_test_data_dir / "CC_Start_test_data.json", "r") as fd:
        CC_Start_dict_test = json.load(fd)
    with open(vitabel_test_data_dir / "CC_Stop_test_data.json", "r") as fd:
        CC_Stop_dict_test = json.load(fd)

    starts = np.array(CC_Start_dict_test["time_index"])
    stops = np.array(CC_Stop_dict_test["time_index"])

    periods_test = np.empty(starts.size + stops.size, dtype=starts.dtype)
    periods_test[0::2] = starts
    periods_test[1::2] = stops

    assert (cc_periods == periods_test).all()

    assert_matches_golden(
        "analysis_cycle_duration_absolute",
        [summarize_series(label) for label in cardio_object.labels],
        mode="values",
    )


def test_cycle_duration_analysis_prefers_cc_channel():
    recording = Vitals()
    recording.add_channel(Channel("cc_depth", np.arange(0, 30, 0.6), np.ones(50)))
    recording.add_channel(Channel("cc", np.arange(0, 30, 0.6)))
    recording.cycle_duration_analysis()
    assert recording.get_channel("cc").labels
    assert not recording.get_channel("cc_depth").labels


def test_etco2_keyword_arguments():
    recording = Vitals()
    recording.add_channel(Channel("capnography", np.arange(10.0), np.zeros(10)))
    with pytest.raises(TypeError, match="breath_thresh"):
        recording.compute_etco2_and_ventilations(breath_thresh=4)
    with pytest.raises(TypeError, match="Cannot specify both"):
        recording.compute_etco2_and_ventilations(breath_threshold=2, breaththresh=4)


def _square_capnogram(baseline=0.0, plateau=35.0):
    """60 s at 100 Hz: 10 breaths (3 s expiration with a 0.4 s upstroke,
    3 s inspiration with a 0.2 s downstroke)."""
    time = np.arange(0, 60, 0.01)
    phase = time % 6
    shape = np.clip(phase / 0.4, 0, 1) * (1 - np.clip((phase - 3) / 0.2, 0, 1))
    return Channel(
        "capnography",
        pd.to_timedelta(time, unit="s"),
        baseline + (plateau - baseline) * shape,
    )


_NO_BREATHS = {
    "flat at 0": Channel(
        "capnography", pd.to_timedelta(np.arange(6000) / 100, unit="s"), np.zeros(6000)
    ),
    "flat at 40": Channel(
        "capnography",
        pd.to_timedelta(np.arange(6000) / 100, unit="s"),
        np.full(6000, 40.0),
    ),
    "dips without peaks": _square_capnogram(baseline=1, plateau=2),
}


@pytest.mark.parametrize("mode", ["filter", "threshold"])
@pytest.mark.parametrize("case", list(_NO_BREATHS))
def test_etco2_detection_without_breaths(mode, case, caplog):
    """Signals without detectable breaths give empty labels (and a warning)
    instead of an IndexError."""
    from vitabel.analysis.ventilation.capnography import (
        detect_etco2_and_ventilations,
    )

    etco2, ventilations = detect_etco2_and_ventilations(_NO_BREATHS[case], mode=mode)
    assert etco2.name == "etco2_from_capnography"
    assert ventilations.name == "ventilations_from_capnography"
    assert len(etco2) == 0 or len(ventilations) == 0


def test_etco2_detection_threshold_mode_single_inspiration():
    """A single inspiration flank (no complete breath) in the ``threshold``
    mode."""
    from vitabel.analysis.ventilation.capnography import (
        detect_etco2_and_ventilations,
    )

    capnogram = Channel(
        "capnography",
        pd.to_timedelta(np.arange(6000) / 100, unit="s"),
        np.r_[np.full(2000, 35.0), np.zeros(4000)],
    )
    etco2, ventilations = detect_etco2_and_ventilations(capnogram, mode="threshold")
    assert len(etco2) == len(ventilations) == 0


def test_etco2_detection_baseline_above_breath_threshold(caplog):
    """With a baseline above ``breath_threshold`` (e.g. rebreathing), the
    ``filter`` mode finds no ventilations; the ``threshold`` mode detects
    the flanks and is not affected."""
    from vitabel.analysis.ventilation.capnography import (
        detect_etco2_and_ventilations,
    )

    capnogram = _square_capnogram(baseline=6)
    etco2, ventilations = detect_etco2_and_ventilations(capnogram, mode="filter")
    assert len(ventilations) == 0
    assert "No ventilations detected" in caplog.text
    etco2, ventilations = detect_etco2_and_ventilations(capnogram, mode="threshold")
    assert 8 <= len(ventilations) <= 11


def test_etco2_detection_without_breaths_in_recording(caplog):
    recording = Vitals()
    recording.add_channel(_square_capnogram(baseline=6))
    recording.compute_etco2_and_ventilations()
    assert set(recording.get_label_names()) == {
        "etco2_from_capnography",
        "ventilations_from_capnography",
    }
    assert "No ventilations detected" in caplog.text


@pytest.mark.parametrize("mode", ["filter", "threshold"])
def test_etco2_detection_regular_breaths(mode):
    """Both modes find the 10 breaths of a clean capnogram."""
    from vitabel.analysis.ventilation.capnography import (
        detect_etco2_and_ventilations,
    )

    etco2, ventilations = detect_etco2_and_ventilations(_square_capnogram(), mode=mode)
    assert 8 <= len(ventilations) <= 11
    assert len(etco2) == len(ventilations)
    np.testing.assert_allclose(etco2.get_data().data, 35.0, atol=0.5)


@pytest.mark.parametrize("mode", ["fliter", "Filter", ""])
def test_etco2_detection_unknown_mode(mode):
    from vitabel.analysis.ventilation.capnography import (
        detect_etco2_and_ventilations,
    )

    with pytest.raises(ValueError, match="Unknown mode"):
        detect_etco2_and_ventilations(_square_capnogram(), mode=mode)
    recording = Vitals()
    recording.add_channel(_square_capnogram())
    with pytest.raises(ValueError, match="Unknown mode"):
        recording.compute_etco2_and_ventilations(mode=mode)
    assert recording.get_label_names() == []


def _capnogram_with_onsets(baseline=0.0, noise=0.0, absolute=False, seed=0):
    """Synthetic capnogram (125 Hz, 30 breaths of 6 s) with known onsets of
    the CO₂ rise: the CO₂ rises linearly from ``baseline`` within 0.4 s, starting
    1 s into each breath, and drops at 4.5 s (inspiration)."""
    rng = np.random.default_rng(seed)
    seconds = np.arange(0, 180, 1 / 125)
    phase = seconds % 6
    rise = np.clip((phase - 1.0) / 0.4, 0, 1)
    plateau = 35 + 2 * np.clip(phase - 1.4, 0, None) / 3
    fall = np.clip((phase - 4.5) / 0.3, 0, 1)
    co2 = baseline + (plateau - baseline) * rise * (1 - fall)
    co2 = co2 + rng.normal(0, noise, len(seconds))
    start = pd.Timestamp("2024-01-01 10:00:00") if absolute else pd.Timedelta(0)
    time_index = start + pd.to_timedelta(seconds, unit="s")
    onsets = start + pd.to_timedelta(np.arange(30) * 6 + 1.0, unit="s")
    return Channel("capnography", time_index, co2), onsets


def _onset_errors(found, expected):
    """Seconds from each expected onset (except the first and last breath)
    to the closest found one."""
    found = pd.Index(found)
    return np.array(
        [
            np.min(np.abs((found - onset) / pd.Timedelta(1, "s")))
            for onset in expected[1:-1]
        ]
    )


@pytest.mark.parametrize(
    "mode, baseline, noise, breath_threshold",
    [
        ("filter", 0, 0, 2),
        ("filter", 0, 1.0, 2),
        ("filter", 6, 0.2, 8),  # baseline above the default breath_threshold
        ("threshold", 0, 0, 2),
        ("threshold", 6, 0.2, 2),
    ],
)
def test_co2_rise_onsets_synthetic(mode, baseline, noise, breath_threshold):
    from vitabel.analysis.ventilation.capnography import (
        detect_etco2_and_ventilations,
        detect_co2_rise_onsets,
    )

    capnogram, expected = _capnogram_with_onsets(baseline=baseline, noise=noise)
    etco2, ventilations = detect_etco2_and_ventilations(
        capnogram, mode=mode, breath_threshold=breath_threshold
    )
    onsets = detect_co2_rise_onsets(capnogram, ventilations, etco2)

    assert onsets.name == "co2_rise_onsets_from_capnography"
    assert len(onsets) <= len(ventilations)
    # each onset within 50 ms (the upstroke takes 0.4 s, 10 % of it are 40 ms)
    errors = _onset_errors(onsets.get_data().time_index, expected)
    assert np.all(errors <= 0.05), errors


@pytest.mark.parametrize("rise_fraction", [0.0, 0.1, 0.5])
def test_co2_rise_onsets_rise_fraction(rise_fraction):
    """The onset is where the CO₂ reaches the given fraction of the rise."""
    from vitabel.analysis.ventilation.capnography import (
        detect_etco2_and_ventilations,
        detect_co2_rise_onsets,
    )

    capnogram, expected = _capnogram_with_onsets()
    etco2, ventilations = detect_etco2_and_ventilations(capnogram)
    onsets = detect_co2_rise_onsets(
        capnogram, ventilations, etco2, rise_fraction=rise_fraction
    ).get_data()
    # the rise to the etCO₂ value (~37.4 mmHg) is linear within the first 0.4 s
    # (to 35 mmHg), so fractions up to 0.5 are reached at ~0.43 * fraction s
    delay = (onsets.time_index[1:-1] - expected[1:-1]) / pd.Timedelta(1, "s")
    np.testing.assert_allclose(delay, 0.4 * 37.4 / 35 * rise_fraction, atol=0.02)


def test_co2_rise_onsets_absolute_time():
    from vitabel.analysis.ventilation.capnography import (
        detect_etco2_and_ventilations,
        detect_co2_rise_onsets,
    )

    capnogram, expected = _capnogram_with_onsets(absolute=True)
    etco2, ventilations = detect_etco2_and_ventilations(capnogram)
    onsets = detect_co2_rise_onsets(capnogram, ventilations, etco2)
    assert onsets.is_time_absolute()
    assert np.all(_onset_errors(onsets.get_data().time_index, expected) < 0.1)


def test_co2_rise_onsets_without_breaths():
    from vitabel.analysis.ventilation.capnography import (
        detect_etco2_and_ventilations,
        detect_co2_rise_onsets,
    )

    capnogram = _NO_BREATHS["flat at 0"]
    etco2, ventilations = detect_etco2_and_ventilations(capnogram)
    onsets = detect_co2_rise_onsets(capnogram, ventilations, etco2)
    assert len(onsets) == 0


def test_co2_rise_onsets_need_a_following_etco2_value():
    """A ventilation without an etCO₂ value before the next ventilation has
    no onset (instead of the onset of a later breath)."""
    from vitabel.analysis.ventilation.capnography import (
        detect_etco2_and_ventilations,
        detect_co2_rise_onsets,
    )

    capnogram, expected = _capnogram_with_onsets()
    etco2, ventilations = detect_etco2_and_ventilations(capnogram)
    # drop the etCO₂ value of the 10th breath (the first one after its onset)
    etco2_times = etco2.get_data().time_index
    keep = np.arange(len(etco2_times)) != np.searchsorted(etco2_times, expected[10])
    etco2 = Label(
        "etco2_from_capnography",
        time_index=etco2_times[keep],
        data=etco2.get_data().data[keep],
    )

    onsets = detect_co2_rise_onsets(capnogram, ventilations, etco2)
    found = onsets.get_data().time_index
    assert len(onsets) == len(ventilations) - 2  # the last one, and breath 10
    assert np.min(np.abs((found - expected[10]) / pd.Timedelta(1, "s"))) > 1


def test_co2_rise_onsets_invalid_rise_fraction():
    from vitabel.analysis.ventilation.capnography import detect_co2_rise_onsets

    capnogram, _ = _capnogram_with_onsets()
    empty = Label("empty")
    for rise_fraction in (-0.1, 1.0):
        with pytest.raises(ValueError, match="rise_fraction"):
            detect_co2_rise_onsets(capnogram, empty, empty, rise_fraction)


def test_compute_co2_rise_onsets():
    recording = Vitals()
    capnogram, expected = _capnogram_with_onsets()
    recording.add_channel(capnogram)
    with pytest.raises(ValueError, match="run compute_etco2_and_ventilations"):
        recording.compute_co2_rise_onsets()

    recording.compute_etco2_and_ventilations(mode="threshold")
    recording.compute_co2_rise_onsets()

    onsets = recording.get_label("co2_rise_onsets_from_capnography")
    assert onsets.anchored_channel is capnogram
    assert onsets.plotstyle["marker"] == "^"
    assert onsets.metadata["rise_fraction"] == 0.1
    assert np.all(_onset_errors(onsets.get_data().time_index, expected) < 0.1)


@pytest.mark.golden
def test_cycle_duration_analysis_relative():
    len_pause_range = [0, 10, 10, 5, 1]
    n_compressions_range = np.asarray([30, 20, 2, 20, 20])
    compressions = np.array([0])
    dt = 0.6
    for n_compressions, len_pause in zip(n_compressions_range, len_pause_range):
        new_compressions = np.linspace(
            compressions[-1] + len_pause,
            compressions[-1] + len_pause + n_compressions * dt,
            n_compressions,
        )
        compressions = np.append(compressions, new_compressions)

    cardio_object = Vitals()
    CC_channel = Channel("cc", compressions)
    cardio_object.add_channel(CC_channel)
    cardio_object.cycle_duration_analysis()
    assert cardio_object.labels
    assert "cc_periods" in cardio_object.get_label_names()

    assert_matches_golden(
        "analysis_cycle_duration_relative",
        [summarize_series(label) for label in cardio_object.labels],
        mode="values",
    )


@pytest.mark.golden
def test_acceleration_CC_period_dection_absolute(vitabel_test_data_dir):
    file_path = vitabel_test_data_dir / "sample_signals" / "Accelerometer.csv.bz2"
    co_df = pd.read_csv(file_path)
    t = co_df["Time / s"]
    data = co_df["CPR Acceleration"]
    cardio_object = Vitals()
    acc_channel = Channel(
        "cpr_acceleration", t, data, time_start=pd.Timestamp(2024, 1, 1, 0, 0, 0)
    )
    cardio_object.channels.append(acc_channel)
    cardio_object.find_CC_periods_acc()
    cc_periods = cardio_object.get_label("cc_periods").to_dict()["time_index"]

    with open(vitabel_test_data_dir / "CC_Start_acc_test_data.json", "r") as fd:
        CC_Start_dict_test = json.load(fd)
    with open(vitabel_test_data_dir / "CC_Stop_acc_test_data.json", "r") as fd:
        CC_Stop_dict_test = json.load(fd)

    starts = np.array(CC_Start_dict_test["time_index"])
    stops = np.array(CC_Stop_dict_test["time_index"])

    periods_test = np.empty(starts.size + stops.size, dtype=starts.dtype)
    periods_test[0::2] = starts
    periods_test[1::2] = stops

    assert (cc_periods == periods_test).all()

    assert_matches_golden(
        "analysis_cc_periods_acc_absolute",
        [summarize_series(label) for label in cardio_object.labels],
        mode="values",
    )


@pytest.mark.golden
def test_acceleration_CC_period_dection_relative(vitabel_test_data_dir):
    file_path = vitabel_test_data_dir / "sample_signals" / "Accelerometer.csv.bz2"
    co_df = pd.read_csv(file_path)
    t = co_df["Time / s"]
    data = co_df["CPR Acceleration"]
    cardio_object = Vitals()
    acc_channel = Channel("cpr_acceleration", t, data)
    cardio_object.channels.append(acc_channel)
    cardio_object.find_CC_periods_acc()
    assert cardio_object.labels
    assert "cc_periods" in cardio_object.get_label_names()

    assert_matches_golden(
        "analysis_cc_periods_acc_relative",
        [summarize_series(label) for label in cardio_object.labels],
        mode="values",
    )


@pytest.mark.golden
def test_rosc_detection_absolute_time(vitabel_test_data_dir):
    file_path1 = vitabel_test_data_dir / "sample_signals" / "Accelerometer.csv.bz2"
    co_df = pd.read_csv(file_path1)
    acctime = co_df["Time / s"]
    acc = co_df["CPR Acceleration"]
    cardio_object = Vitals()
    acc_channel = Channel(
        "cpr_acceleration", acctime, acc, time_start=pd.Timestamp(2024, 1, 1, 0, 0, 0)
    )
    cardio_object.channels.append(acc_channel)

    file_path2 = vitabel_test_data_dir / "sample_signals" / "ShockElectrodes.csv.bz2"
    co_df = pd.read_csv(file_path2)
    ecgtime = co_df["Time / s"]
    ecg = co_df["Pads"]
    print(f"ECG-Mean  {np.mean(np.abs(ecg))}")
    ecg_channel = Channel(
        "ecg_pads", ecgtime, ecg, time_start=pd.Timestamp(2024, 1, 1, 0, 0, 0)
    )
    cardio_object.channels.append(ecg_channel)
    cardio_object.predict_circulation()
    assert cardio_object.labels

    assert_matches_golden(
        "analysis_rosc_absolute",
        [summarize_series(label) for label in cardio_object.labels],
        mode="values",
    )


@pytest.mark.golden
def test_rosc_detection_relative_time(vitabel_test_data_dir):
    file_path1 = vitabel_test_data_dir / "sample_signals" / "Accelerometer.csv.bz2"
    co_df = pd.read_csv(file_path1)
    acctime = co_df["Time / s"]
    acc = co_df["CPR Acceleration"]
    cardio_object = Vitals()
    acc_channel = Channel("cpr_acceleration", acctime, acc)
    cardio_object.channels.append(acc_channel)

    file_path2 = vitabel_test_data_dir / "sample_signals" / "ShockElectrodes.csv.bz2"
    co_df = pd.read_csv(file_path2)
    ecgtime = co_df["Time / s"]
    ecg = co_df["Pads"]
    print(f"ECG-Mean  {np.mean(np.abs(ecg))}")
    ecg_channel = Channel("ecg_pads", ecgtime, ecg)
    cardio_object.channels.append(ecg_channel)
    cardio_object.predict_circulation()
    assert cardio_object.labels

    assert_matches_golden(
        "analysis_rosc_relative",
        [summarize_series(label) for label in cardio_object.labels],
        mode="values",
    )


def test_real_evaluation(zoll_vitals_copy):
    cardio_recording = zoll_vitals_copy
    cardio_recording.compute_etco2_and_ventilations()
    assert cardio_recording.labels
    assert "ventilations_from_capnography" in cardio_recording.get_label_names()
    assert "etco2_from_capnography" in cardio_recording.get_label_names()

    cardio_recording.cycle_duration_analysis()
    assert "cc_periods" in cardio_recording.get_label_names()
    cardio_recording.predict_circulation()


def test_analysis_exception_for_missing_data(caplog):
    cardio_recording = Vitals()
    with pytest.raises(ValueError, match="Channel specification was ambiguous"):
        cardio_recording.compute_etco2_and_ventilations()
    with pytest.raises(ValueError, match="Channel specification was ambiguous"):
        cardio_recording.find_CC_periods_acc()
    with pytest.raises(
        ValueError, match="Could not identify channels with single chest compressions."
    ):
        cardio_recording.cycle_duration_analysis()
    with pytest.raises(ValueError, match="Channel specification was ambiguous"):
        cardio_recording.predict_circulation()

    assert len(cardio_recording.labels) == 0


@pytest.mark.golden
def test_area_under_threshold_computation():
    vital_case = Vitals()

    vital_case.add_data_from_DataFrame(
        pd.DataFrame(
            index=pd.date_range(
                start="2024-04-04 10:00:00", end="2024-04-04 12:00:00", periods=100
            ),
            data=np.array(
                [
                    42 * np.ones(100),
                    [
                        (-1) ** (k // 2) for k in range(100)
                    ],  # +1, +1, -1, -1, +1, +1, -1, -1, ...
                ]
            ).transpose(),
        )
    )
    threshold_metric = vital_case.area_under_threshold(source="0", threshold=10)
    assert threshold_metric.duration_under_threshold == pd.Timedelta(0)
    assert threshold_metric.time_weighted_average_under_threshold.value == 0

    threshold_metric = vital_case.area_under_threshold(source="0", threshold=100)
    assert threshold_metric.duration_under_threshold == pd.Timedelta(2, unit="h")
    assert threshold_metric.time_weighted_average_under_threshold.value == 100 - 42
    assert threshold_metric.observational_interval_duration == pd.Timedelta(2, unit="h")
    assert threshold_metric.area_under_threshold.unit == "minutes × value units"
    assert threshold_metric.area_under_threshold.value == (100 - 42) * 60 * 2

    threshold_metric = vital_case.area_under_threshold(source="1", threshold=0)
    assert threshold_metric.observational_interval_duration == pd.Timedelta(2, unit="h")
    assert abs(
        threshold_metric.duration_under_threshold - pd.Timedelta(hours=1)
    ) <= pd.Timedelta(microseconds=1)

    assert_matches_golden(
        "analysis_area_under_threshold_synthetic",
        {
            f"{source}_{threshold}": vital_case.area_under_threshold(
                source=source, threshold=threshold
            )
            for source, threshold in [("0", 10), ("0", 100), ("1", 0), ("1", 0.5)]
        },
        mode="values",
    )


def test_add_eolife_ventilatory_feedback(vitabel_test_data_dir):
    """Test loading EOlife ventilatory feedback CSV file."""
    collection = Vitals()
    eolife_file = (
        vitabel_test_data_dir
        / "sample_signals"
        / "eolife_test_file_with_empty_values.csv"
    )
    collection.add_ventilatory_feedback(eolife_file)
    # Check that at least one channel is present and not empty
    assert len(collection.channels) == 9
    assert all(
        hasattr(channel, "data") and len(channel.data) > 0
        for channel in collection.channels
    )

    # Furthermore, check for expected channel names
    expected_channels = [
        "Cycle number",
        "Ti",
        "Te",
        "Tp",
        "Freq",
        "Vi",
        "Vt",
        "Leakage",
        "Leakage ratio",
    ]
    actual_channel_names = [channel.name for channel in collection.channels]
    assert all(name in actual_channel_names for name in expected_channels)
    assert max([len(Channel) for Channel in collection.channels]) == 47


# === Tests for _find_segments_above_threshold helper ===


class TestFindSegmentsAboveThreshold:
    """Tests for the _find_segments_above_threshold helper function."""

    @pytest.fixture
    def make_time_index(self):
        """Factory fixture to create DatetimeIndex with millisecond resolution."""

        def _make_time_index(n_points, start="2024-01-01", freq_ms=1):
            return pd.date_range(
                start=start, periods=n_points, freq=pd.Timedelta(freq_ms, "ms")
            )

        return _make_time_index

    def test_empty_input(self, make_time_index):
        """Test with empty arrays."""
        from vitabel.analysis.ventilation.phases import _find_segments_above_threshold

        data = np.array([])
        time_index = make_time_index(0)
        threshold = 10.0
        max_gap = np.timedelta64(5, "ms")
        min_duration = np.timedelta64(3, "ms")

        onsets, filtered = _find_segments_above_threshold(
            data, time_index, threshold, max_gap, min_duration
        )

        assert onsets.size == 0
        assert filtered.size == 0

    def test_nothing_above_threshold(self, make_time_index):
        """Test when no values exceed the threshold."""
        from vitabel.analysis.ventilation.phases import _find_segments_above_threshold

        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        time_index = make_time_index(5)
        threshold = 10.0
        max_gap = np.timedelta64(5, "ms")
        min_duration = np.timedelta64(2, "ms")

        onsets, filtered = _find_segments_above_threshold(
            data, time_index, threshold, max_gap, min_duration
        )

        assert onsets.size == 0
        assert filtered.size == 0

    def test_single_segment_above_threshold(self, make_time_index):
        """Test with a single contiguous segment above threshold."""
        from vitabel.analysis.ventilation.phases import _find_segments_above_threshold

        # Data: indices 2-5 are above threshold (value 15)
        data = np.array([1.0, 2.0, 15.0, 15.0, 15.0, 15.0, 3.0, 4.0])
        time_index = make_time_index(8)
        threshold = 10.0
        max_gap = np.timedelta64(5, "ms")
        min_duration = np.timedelta64(2, "ms")

        onsets, filtered = _find_segments_above_threshold(
            data, time_index, threshold, max_gap, min_duration
        )

        # Should detect one segment starting at index 2
        assert len(onsets) == 1
        assert onsets[0] == 2
        assert len(filtered) == 1
        assert filtered[0] == 2

    def test_multiple_segments_with_large_gap(self, make_time_index):
        """Test with multiple segments separated by gaps larger than max_gap."""
        from vitabel.analysis.ventilation.phases import _find_segments_above_threshold

        # Two segments: indices 1-2 and 6-7 (gap of 3 indices = 3ms)
        data = np.array([1.0, 15.0, 15.0, 1.0, 1.0, 1.0, 15.0, 15.0, 1.0])
        time_index = make_time_index(9)
        threshold = 10.0
        max_gap = np.timedelta64(2, "ms")  # Gap of 3ms is larger
        min_duration = np.timedelta64(1, "ms")

        onsets, filtered = _find_segments_above_threshold(
            data, time_index, threshold, max_gap, min_duration
        )

        # Should detect two separate segments
        assert len(onsets) == 2
        assert list(onsets) == [1, 6]
        assert len(filtered) == 2
        assert list(filtered) == [1, 6]

    def test_segments_merged_when_gap_small(self, make_time_index):
        """Test that segments are merged when gap is smaller than max_gap."""
        from vitabel.analysis.ventilation.phases import _find_segments_above_threshold

        # Two segments: indices 1-2 and 4-5 (gap of 1 index = 1ms)
        data = np.array([1.0, 15.0, 15.0, 1.0, 15.0, 15.0, 1.0])
        time_index = make_time_index(7)
        threshold = 10.0
        max_gap = np.timedelta64(2, "ms")  # Gap of 1ms is smaller, so merge
        min_duration = np.timedelta64(1, "ms")

        onsets, filtered = _find_segments_above_threshold(
            data, time_index, threshold, max_gap, min_duration
        )

        # Should detect one merged segment starting at index 1
        assert len(onsets) == 1
        assert onsets[0] == 1
        assert len(filtered) == 1

    def test_short_segment_filtered_out(self, make_time_index):
        """Test that segments shorter than min_duration are filtered."""
        from vitabel.analysis.ventilation.phases import _find_segments_above_threshold

        # Single point above threshold at index 3 (duration = 0ms)
        data = np.array([1.0, 1.0, 1.0, 15.0, 1.0, 1.0])
        time_index = make_time_index(6)
        threshold = 10.0
        max_gap = np.timedelta64(5, "ms")
        min_duration = np.timedelta64(2, "ms")  # Requires at least 2ms duration

        onsets, filtered = _find_segments_above_threshold(
            data, time_index, threshold, max_gap, min_duration
        )

        # Onset detected but filtered out due to short duration
        assert len(onsets) == 1
        assert onsets[0] == 3
        assert len(filtered) == 0

    def test_mixed_segments_some_filtered(self, make_time_index):
        """Test with multiple segments where some are filtered by duration."""
        from vitabel.analysis.ventilation.phases import _find_segments_above_threshold

        # Segment 1: indices 1-4 (3ms duration) - should pass
        # Segment 2: index 8 only (0ms duration) - should be filtered
        data = np.array([1.0, 15.0, 15.0, 15.0, 15.0, 1.0, 1.0, 1.0, 15.0, 1.0])
        time_index = make_time_index(10)
        threshold = 10.0
        max_gap = np.timedelta64(2, "ms")
        min_duration = np.timedelta64(2, "ms")

        onsets, filtered = _find_segments_above_threshold(
            data, time_index, threshold, max_gap, min_duration
        )

        # Two onsets detected, but only the first passes duration filter
        assert len(onsets) == 2
        assert list(onsets) == [1, 8]
        assert len(filtered) == 1
        assert filtered[0] == 1

    def test_all_values_above_threshold(self, make_time_index):
        """Test when all values exceed the threshold."""
        from vitabel.analysis.ventilation.phases import _find_segments_above_threshold

        data = np.array([15.0, 20.0, 25.0, 30.0, 35.0])
        time_index = make_time_index(5)
        threshold = 10.0
        max_gap = np.timedelta64(5, "ms")
        min_duration = np.timedelta64(2, "ms")

        onsets, filtered = _find_segments_above_threshold(
            data, time_index, threshold, max_gap, min_duration
        )

        # One segment starting at index 0
        assert len(onsets) == 1
        assert onsets[0] == 0
        assert len(filtered) == 1
        assert filtered[0] == 0

    def test_threshold_boundary(self, make_time_index):
        """Test that values exactly at threshold are NOT included (> not >=)."""
        from vitabel.analysis.ventilation.phases import _find_segments_above_threshold

        data = np.array([10.0, 10.0, 10.0, 11.0, 10.0])
        time_index = make_time_index(5)
        threshold = 10.0
        max_gap = np.timedelta64(5, "ms")
        min_duration = np.timedelta64(0, "ms")

        onsets, filtered = _find_segments_above_threshold(
            data, time_index, threshold, max_gap, min_duration
        )

        # Only index 3 is above threshold (value 11 > 10)
        assert len(onsets) == 1
        assert onsets[0] == 3

    def test_realistic_timescale(self, make_time_index):
        """Test with realistic millisecond timescales used in respiratory detection."""
        from vitabel.analysis.ventilation.phases import _find_segments_above_threshold

        # Simulate 100ms of data at 1ms resolution
        # Segment from 20-40ms (20ms duration), gap, segment from 60-70ms (10ms)
        data = np.zeros(100)
        data[20:41] = 50.0  # 21 points = 20ms duration
        data[60:71] = 50.0  # 11 points = 10ms duration
        time_index = make_time_index(100)

        threshold = 10.0
        max_gap = np.timedelta64(15, "ms")
        min_duration = np.timedelta64(12, "ms")

        onsets, filtered = _find_segments_above_threshold(
            data, time_index, threshold, max_gap, min_duration
        )

        # Both segments detected, but only first passes 12ms duration filter
        assert len(onsets) == 2
        assert list(onsets) == [20, 60]
        assert len(filtered) == 1
        assert filtered[0] == 20


class TestFilterAlternatingPhases:
    """Tests for the _filter_alternating_phases helper function.

    This function ensures respiratory phases alternate by keeping only the first
    candidate in each interval defined by anchor phases.
    """

    def test_empty_candidates(self):
        """Test with empty candidate array."""
        from vitabel.analysis.ventilation.phases import _filter_alternating_phases

        candidates = np.array([], dtype=int)
        anchors = np.array([100, 200, 300])

        result = _filter_alternating_phases(candidates, anchors)

        assert result.size == 0

    def test_empty_anchors(self):
        """Test with empty anchor array - should return candidates unchanged."""
        from vitabel.analysis.ventilation.phases import _filter_alternating_phases

        candidates = np.array([50, 150, 250])
        anchors = np.array([], dtype=int)

        result = _filter_alternating_phases(candidates, anchors)

        np.testing.assert_array_equal(result, candidates)

    def test_both_empty(self):
        """Test with both arrays empty."""
        from vitabel.analysis.ventilation.phases import _filter_alternating_phases

        candidates = np.array([], dtype=int)
        anchors = np.array([], dtype=int)

        result = _filter_alternating_phases(candidates, anchors)

        assert result.size == 0

    def test_docstring_example(self):
        """Test the example from the docstring.

        Anchors at [100, 200, 300], candidates at [50, 120, 150, 250]:
        - Interval (-inf, 100]: candidate 50, keep 50
        - Interval (100, 200]: candidates 120, 150, keep 120 (first only)
        - Interval (200, 300]: candidate 250, keep 250
        Result: [50, 120, 250]
        """
        from vitabel.analysis.ventilation.phases import _filter_alternating_phases

        candidates = np.array([50, 120, 150, 250])
        anchors = np.array([100, 200, 300])

        result = _filter_alternating_phases(candidates, anchors)

        np.testing.assert_array_equal(result, np.array([50, 120, 250]))

    def test_single_candidate_per_interval(self):
        """Test when each interval already has at most one candidate."""
        from vitabel.analysis.ventilation.phases import _filter_alternating_phases

        candidates = np.array([50, 150, 250, 350])
        anchors = np.array([100, 200, 300, 400])

        result = _filter_alternating_phases(candidates, anchors)

        np.testing.assert_array_equal(result, candidates)

    def test_multiple_candidates_per_interval(self):
        """Test filtering when multiple candidates fall in same interval."""
        from vitabel.analysis.ventilation.phases import _filter_alternating_phases

        # All candidates in interval (100, 200]
        candidates = np.array([110, 120, 130, 140, 150])
        anchors = np.array([100, 200])

        result = _filter_alternating_phases(candidates, anchors)

        # Should keep only the first one
        np.testing.assert_array_equal(result, np.array([110]))

    def test_candidate_before_first_anchor(self):
        """Test that candidates before the first anchor are included."""
        from vitabel.analysis.ventilation.phases import _filter_alternating_phases

        candidates = np.array([10, 20, 30, 150])
        anchors = np.array([100, 200])

        result = _filter_alternating_phases(candidates, anchors)

        # First candidate before anchor (10) + first in (100,200] interval (150)
        np.testing.assert_array_equal(result, np.array([10, 150]))

    def test_candidate_after_last_anchor(self):
        """Test that candidates after the last anchor are included."""
        from vitabel.analysis.ventilation.phases import _filter_alternating_phases

        candidates = np.array([50, 150, 350, 400])
        anchors = np.array([100, 200, 300])

        result = _filter_alternating_phases(candidates, anchors)

        # 50 in (-inf, 100], 150 in (100, 200], 350 first in (300, +inf)
        np.testing.assert_array_equal(result, np.array([50, 150, 350]))

    def test_candidate_exactly_at_anchor(self):
        """Test behavior when candidate equals an anchor value.

        Candidate at anchor_i is NOT > anchor_i (lower bound), so it doesn't
        fall in the interval (anchor_i, anchor_{i+1}]. Only candidates strictly
        greater than a boundary are included in that interval.
        """
        from vitabel.analysis.ventilation.phases import _filter_alternating_phases

        candidates = np.array([100, 150, 200])
        anchors = np.array([100, 200, 300])

        result = _filter_alternating_phases(candidates, anchors)

        # 100 is NOT > 100 (lower bound of interval (100, 200]), so excluded
        # 150 in (100, 200] -> keep 150
        # 200 is NOT > 200 (lower bound of interval (200, 300]), so excluded
        np.testing.assert_array_equal(result, np.array([150]))

    def test_single_anchor(self):
        """Test with only one anchor point."""
        from vitabel.analysis.ventilation.phases import _filter_alternating_phases

        candidates = np.array([50, 60, 150, 160])
        anchors = np.array([100])

        result = _filter_alternating_phases(candidates, anchors)

        # 50 first in (-inf, 100], 150 first in (100, +inf)
        np.testing.assert_array_equal(result, np.array([50, 150]))

    def test_single_candidate(self):
        """Test with only one candidate."""
        from vitabel.analysis.ventilation.phases import _filter_alternating_phases

        candidates = np.array([150])
        anchors = np.array([100, 200, 300])

        result = _filter_alternating_phases(candidates, anchors)

        np.testing.assert_array_equal(result, np.array([150]))


class TestCreatePhaseIntervals:
    """Tests for _create_phase_intervals helper function."""

    def test_empty_insp_begins(self):
        """Test with empty inspiration begins."""
        from vitabel.analysis.ventilation.phases import _create_phase_intervals

        insp = pd.DatetimeIndex([])
        exp = pd.DatetimeIndex(["2021-01-01 00:00:02", "2021-01-01 00:00:06"])

        insp_ivl, exp_ivl = _create_phase_intervals(insp, exp)

        assert insp_ivl == []
        assert exp_ivl == []

    def test_empty_exp_begins(self):
        """Test with empty expiration begins."""
        from vitabel.analysis.ventilation.phases import _create_phase_intervals

        insp = pd.DatetimeIndex(["2021-01-01 00:00:00", "2021-01-01 00:00:04"])
        exp = pd.DatetimeIndex([])

        insp_ivl, exp_ivl = _create_phase_intervals(insp, exp)

        assert insp_ivl == []
        assert exp_ivl == []

    def test_both_empty(self):
        """Test with both inputs empty."""
        from vitabel.analysis.ventilation.phases import _create_phase_intervals

        insp = pd.DatetimeIndex([])
        exp = pd.DatetimeIndex([])

        insp_ivl, exp_ivl = _create_phase_intervals(insp, exp)

        assert insp_ivl == []
        assert exp_ivl == []

    def test_docstring_example(self):
        """Verify the docstring example works correctly."""
        from vitabel.analysis.ventilation.phases import _create_phase_intervals

        insp = pd.DatetimeIndex(["2021-01-01 00:00:00", "2021-01-01 00:00:04"])
        exp = pd.DatetimeIndex(["2021-01-01 00:00:02", "2021-01-01 00:00:06"])

        insp_ivl, exp_ivl = _create_phase_intervals(insp, exp)

        # Inspiration intervals: (insp[0], exp[0]), (insp[1], exp[1])
        assert len(insp_ivl) == 2
        assert insp_ivl[0] == (
            pd.Timestamp("2021-01-01 00:00:00"),
            pd.Timestamp("2021-01-01 00:00:02"),
        )
        assert insp_ivl[1] == (
            pd.Timestamp("2021-01-01 00:00:04"),
            pd.Timestamp("2021-01-01 00:00:06"),
        )

        # Expiration intervals: (exp[0], insp[1])
        assert len(exp_ivl) == 1
        assert exp_ivl[0] == (
            pd.Timestamp("2021-01-01 00:00:02"),
            pd.Timestamp("2021-01-01 00:00:04"),
        )

    def test_single_insp_single_exp(self):
        """Test with single inspiration and expiration."""
        from vitabel.analysis.ventilation.phases import _create_phase_intervals

        insp = pd.DatetimeIndex(["2021-01-01 00:00:00"])
        exp = pd.DatetimeIndex(["2021-01-01 00:00:02"])

        insp_ivl, exp_ivl = _create_phase_intervals(insp, exp)

        # One insp interval (insp -> exp), no exp intervals
        assert len(insp_ivl) == 1
        assert insp_ivl[0] == (
            pd.Timestamp("2021-01-01 00:00:00"),
            pd.Timestamp("2021-01-01 00:00:02"),
        )
        assert exp_ivl == []

    def test_exp_before_insp(self):
        """Test when expiration starts before first inspiration."""
        from vitabel.analysis.ventilation.phases import _create_phase_intervals

        insp = pd.DatetimeIndex(["2021-01-01 00:00:02", "2021-01-01 00:00:06"])
        exp = pd.DatetimeIndex(["2021-01-01 00:00:00", "2021-01-01 00:00:04"])

        insp_ivl, exp_ivl = _create_phase_intervals(insp, exp)

        # Inspiration: insp[0]=:02 < e_last=:04, insp[1]=:06 NOT < :04
        # So only insp[0] can pair with exp after :02, which is exp[1]=:04
        assert len(insp_ivl) == 1
        assert insp_ivl[0] == (
            pd.Timestamp("2021-01-01 00:00:02"),
            pd.Timestamp("2021-01-01 00:00:04"),
        )

        # Expiration: exp[0]=:00 < i_last=:06, exp[1]=:04 < :06
        # So exp[0] and exp[1] can pair with insp after :00, which are :02 and :06
        assert len(exp_ivl) == 2
        assert exp_ivl[0] == (
            pd.Timestamp("2021-01-01 00:00:00"),
            pd.Timestamp("2021-01-01 00:00:02"),
        )
        assert exp_ivl[1] == (
            pd.Timestamp("2021-01-01 00:00:04"),
            pd.Timestamp("2021-01-01 00:00:06"),
        )

    def test_multiple_cycles(self):
        """Test with multiple complete respiratory cycles."""
        from vitabel.analysis.ventilation.phases import _create_phase_intervals

        # 3 inspirations, 3 expirations alternating
        insp = pd.DatetimeIndex(
            ["2021-01-01 00:00:00", "2021-01-01 00:00:04", "2021-01-01 00:00:08"]
        )
        exp = pd.DatetimeIndex(
            ["2021-01-01 00:00:02", "2021-01-01 00:00:06", "2021-01-01 00:00:10"]
        )

        insp_ivl, exp_ivl = _create_phase_intervals(insp, exp)

        # All 3 inspirations have following expirations
        assert len(insp_ivl) == 3

        # Only first 2 expirations have following inspirations
        assert len(exp_ivl) == 2

    def test_insp_ends_last(self):
        """Test when inspiration is the last phase (no following expiration)."""
        from vitabel.analysis.ventilation.phases import _create_phase_intervals

        insp = pd.DatetimeIndex(["2021-01-01 00:00:00", "2021-01-01 00:00:10"])
        exp = pd.DatetimeIndex(["2021-01-01 00:00:02"])

        insp_ivl, exp_ivl = _create_phase_intervals(insp, exp)

        # Only insp[0] can pair (< e_last=:02), insp[1]=:10 NOT < :02
        assert len(insp_ivl) == 1
        assert insp_ivl[0] == (
            pd.Timestamp("2021-01-01 00:00:00"),
            pd.Timestamp("2021-01-01 00:00:02"),
        )

        # exp[0]=:02 < i_last=:10, so it can pair with insp > :02 = insp[1]=:10
        assert len(exp_ivl) == 1
        assert exp_ivl[0] == (
            pd.Timestamp("2021-01-01 00:00:02"),
            pd.Timestamp("2021-01-01 00:00:10"),
        )


def _make_vitals_with_ventilation_inputs() -> Vitals:
    """Create a small synthetic recording for ventilation-volume tests."""
    recording = Vitals()
    time_index = pd.to_timedelta(np.arange(9), unit="s")

    flow = Channel(
        "Flow Interpolated",
        time_index=time_index,
        data=np.array([0.0, 2.0, 0.0, -2.0, 0.0, 2.0, 0.0, -2.0, 0.0]),
    )
    pressure = Channel(
        "Pressure Interpolated",
        time_index=time_index,
        data=np.array([1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0]),
    )
    inspiration = IntervalLabel(
        "Inspiration",
        time_index=[
            (pd.Timedelta(seconds=0), pd.Timedelta(seconds=2)),
            (pd.Timedelta(seconds=4), pd.Timedelta(seconds=6)),
        ],
    )
    expiration = IntervalLabel(
        "Expiration",
        time_index=[
            (pd.Timedelta(seconds=2), pd.Timedelta(seconds=4)),
            (pd.Timedelta(seconds=6), pd.Timedelta(seconds=8)),
        ],
    )

    recording.add_channel(flow)
    recording.add_channel(pressure)
    recording.add_global_label(inspiration)
    recording.add_global_label(expiration)
    return recording


class TestComputeVentilationVolumes:
    def test_compute_ventilation_volumes_basic_outputs(self):
        recording = _make_vitals_with_ventilation_inputs()

        recording.compute_ventilation_volumes()

        assert recording.get_channel("Volume")
        assert recording.get_channel("Inspiratory Volume")
        assert recording.get_channel("Expiratory Volume")
        assert recording.get_channel("Cumulative Inspiratory Volume")
        assert recording.get_channel("Cumulative Expiratory Volume")

        rr = recording.get_label("Respiratory Rate")
        np.testing.assert_allclose(rr.data, np.array([15.0]))

        insp_reverse_sum = recording.get_label(
            "Inspiratory Reverse Airflow Sum per Inspiration"
        )
        exp_reverse_sum = recording.get_label(
            "Expiratory Reverse Airflow Sum per Expiration"
        )
        np.testing.assert_allclose(insp_reverse_sum.data, np.array([0.0, 0.0]))
        np.testing.assert_allclose(exp_reverse_sum.data, np.array([0.0, 0.0]))

        assert len(recording.data.get_labels(name="Inspiratory Reverse Airflow")) == 1
        assert len(recording.get_label("Inspiratory Reverse Airflow")) == 0

    def test_compute_ventilation_volumes_repeat_requires_overwrite(self):
        recording = _make_vitals_with_ventilation_inputs()
        recording.compute_ventilation_volumes()

        with pytest.raises(ValueError, match="overwrite_existing_output=True"):
            recording.compute_ventilation_volumes()

    def test_compute_ventilation_volumes_repeat_with_overwrite(self):
        recording = _make_vitals_with_ventilation_inputs()
        recording.compute_ventilation_volumes()
        recording.compute_ventilation_volumes(overwrite_existing_output=True)

        assert len(recording.data.get_channels(name="Volume")) == 1
        assert len(recording.data.get_channels(name="Inspiratory Volume")) == 1
        assert len(recording.data.get_channels(name="Expiratory Volume")) == 1
        assert len(recording.data.get_labels(name="VTinsp")) == 1
        assert len(recording.data.get_labels(name="VTexp")) == 1
        assert len(recording.data.get_labels(name="Respiratory Rate")) == 1

    def test_compute_ventilation_volumes_exact_values(self):
        recording = _make_vitals_with_ventilation_inputs()

        recording.compute_ventilation_volumes()

        volume = recording.get_channel("Volume")
        np.testing.assert_array_equal(
            volume.get_data().time_index,
            pd.to_timedelta([0, 1, 2, 3], unit="s"),
        )
        np.testing.assert_allclose(volume.data, np.array([0.0, 1.0, 2.0, 1.0]))
        assert [label.name for label in volume.labels] == ["VTinsp", "Delta VT"]

        inspiratory_volume = recording.get_channel("Inspiratory Volume")
        np.testing.assert_array_equal(
            inspiratory_volume.get_data().time_index,
            pd.to_timedelta([0, 1, 2], unit="s"),
        )
        np.testing.assert_allclose(inspiratory_volume.data, np.array([0.0, 1.0, 2.0]))

        expiratory_volume = recording.get_channel("Expiratory Volume")
        np.testing.assert_array_equal(
            expiratory_volume.get_data().time_index,
            pd.to_timedelta([0, 1, 4, 5], unit="s"),
        )
        np.testing.assert_allclose(expiratory_volume.data, np.zeros(4))

        cumulative_insp = recording.get_channel("Cumulative Inspiratory Volume")
        np.testing.assert_array_equal(
            cumulative_insp.get_data().time_index,
            pd.to_timedelta([0, 1, 2, 3], unit="s"),
        )
        np.testing.assert_allclose(cumulative_insp.data, np.array([0.0, 1.0, 2.0, 2.0]))

        cumulative_exp = recording.get_channel("Cumulative Expiratory Volume")
        np.testing.assert_array_equal(
            cumulative_exp.get_data().time_index,
            pd.to_timedelta([0, 1, 2, 3], unit="s"),
        )
        np.testing.assert_allclose(cumulative_exp.data, np.array([0.0, 0.0, 0.0, 1.0]))

        np.testing.assert_allclose(
            recording.get_label("Inspiratory Time").data,
            np.array([2.0, 2.0]),
        )
        np.testing.assert_allclose(
            recording.get_label("Expiratory Time").data,
            np.array([2.0, 2.0]),
        )
        np.testing.assert_allclose(
            recording.get_label("Respiratory Rate").data,
            np.array([15.0]),
        )
        np.testing.assert_allclose(
            recording.get_label("Delta VT").data, np.array([0.0])
        )
        np.testing.assert_allclose(recording.get_label("VTinsp").data, np.array([2.0]))
        np.testing.assert_allclose(
            recording.get_label("VTinsp_cum").data, np.array([2.0])
        )
        np.testing.assert_allclose(
            recording.get_label("VTexp_cum").data, np.array([1.0])
        )
        np.testing.assert_allclose(
            recording.get_label("Maximal Inspiratory Airway Pressure").data,
            np.array([3.0, 3.0]),
        )
        np.testing.assert_allclose(
            recording.get_label("Minimal Inspiratory Airway Pressure").data,
            np.array([1.0, 1.0]),
        )

        vt_exp = recording.get_label("VTexp")
        assert len(vt_exp) == 0
        assert vt_exp.data is None
        assert vt_exp.anchored_channel.name == "Expiratory Volume"

    def test_compute_ventilation_volumes_correction_factor_scales_outputs(self):
        recording = _make_vitals_with_ventilation_inputs()

        recording.compute_ventilation_volumes(correction_factor=0.5)

        np.testing.assert_allclose(
            recording.get_channel("Volume").data,
            np.array([0.0, 0.5, 1.0, 0.5]),
        )
        np.testing.assert_allclose(
            recording.get_channel("Cumulative Inspiratory Volume").data,
            np.array([0.0, 0.5, 1.0, 1.0]),
        )
        np.testing.assert_allclose(
            recording.get_channel("Cumulative Expiratory Volume").data,
            np.array([0.0, 0.0, 0.0, 0.5]),
        )
        np.testing.assert_allclose(recording.get_label("VTinsp").data, np.array([1.0]))
        np.testing.assert_allclose(
            recording.get_label("VTinsp_cum").data,
            np.array([1.0]),
        )
        np.testing.assert_allclose(
            recording.get_label("VTexp_cum").data,
            np.array([0.5]),
        )
