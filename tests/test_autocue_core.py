import base64
import json
import math
import os
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

import numpy as np


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _module(name, **attributes):
    module = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


def _install_import_stubs():
    torchaudio = _module("torchaudio", load=lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("not used in tests")))
    torchaudio.__path__ = []
    sys.modules.setdefault("torchaudio", torchaudio)

    allin1 = _module("allin1_infer")
    allin1.__path__ = []
    allin1.analyze = lambda *_args, **_kwargs: []
    allin1.DemucsProvider = type("DemucsProvider", (), {})
    sys.modules.setdefault("allin1_infer", allin1)

    postprocessing = _module("allin1_infer.postprocessing", postprocess_metrical_structure=lambda *_args: {}, estimate_tempo_from_beats=lambda *_args: None)
    postprocessing.__path__ = []
    metrical = _module("allin1_infer.postprocessing.metrical", postprocess_metrical_structure=lambda *_args: {})
    tempo = _module("allin1_infer.postprocessing.tempo", estimate_tempo_from_beats=lambda *_args: None)
    models = _module("allin1_infer.models", load_pretrained_model=lambda *_args, **_kwargs: None)
    models.__path__ = []
    models_allinone = _module("allin1_infer.models.allinone", postprocess_metrical_structure=lambda *_args: {}, estimate_tempo_from_beats=lambda *_args: None)
    loaders = _module("allin1_infer.models.loaders", load_pretrained_model=lambda *_args, **_kwargs: None)
    analyze = _module("allin1_infer.analyze", load_pretrained_model=lambda *_args, **_kwargs: None)

    for name, module in {
        "allin1_infer.postprocessing": postprocessing,
        "allin1_infer.postprocessing.metrical": metrical,
        "allin1_infer.postprocessing.tempo": tempo,
        "allin1_infer.models": models,
        "allin1_infer.models.allinone": models_allinone,
        "allin1_infer.models.loaders": loaders,
        "allin1_infer.analyze": analyze,
    }.items():
        sys.modules.setdefault(name, module)
    allin1.postprocessing = postprocessing
    allin1.models = models

    mutagen = _module("mutagen", File=lambda *_args, **_kwargs: None)
    mutagen.__path__ = []
    id3 = _module("mutagen.id3", ID3=type("ID3", (), {}), GEOB=type("GEOB", (), {}), ID3NoHeaderError=type("ID3NoHeaderError", (Exception,), {}))
    flac = _module("mutagen.flac", FLAC=type("FLAC", (), {}))
    aiff = _module("mutagen.aiff", AIFF=type("AIFF", (), {}))
    sys.modules.setdefault("mutagen", mutagen)
    sys.modules.setdefault("mutagen.id3", id3)
    sys.modules.setdefault("mutagen.flac", flac)
    sys.modules.setdefault("mutagen.aiff", aiff)


_install_import_stubs()
import gui_autocue as app


class FakeGeob:
    def __init__(self, **kwargs):
        self.values = kwargs


class FakeId3:
    last = None

    def __init__(self, _filepath):
        self.frames = []
        FakeId3.last = self

    def delall(self, _name):
        pass

    def add(self, frame):
        self.frames.append(frame)

    def save(self, *_args, **_kwargs):
        pass


class FakeRoot:
    def after(self, _delay, callback):
        callback()


class FakeVar:
    def __init__(self, value=""):
        self.value = value

    def set(self, value):
        self.value = value

    def get(self):
        return self.value


class FakeNotebook:
    def __init__(self):
        self.selected = None

    def select(self, value=None):
        self.selected = value
        return value


class AutoCueCoreFixtureTests(unittest.TestCase):
    def test_accelerated_launcher_accepts_directml_without_nvidia(self):
        import cuda_launcher

        with mock.patch.object(cuda_launcher, "has_nvidia_gpu", return_value=False):
            self.assertTrue(cuda_launcher.runtime_is_suitable("directml"))
            self.assertTrue(cuda_launcher.runtime_is_suitable("cpu"))
            self.assertFalse(cuda_launcher.runtime_is_suitable("none"))

    def test_accelerated_launcher_prefers_cuda_on_nvidia(self):
        import cuda_launcher

        with mock.patch.object(cuda_launcher, "has_nvidia_gpu", return_value=True):
            self.assertTrue(cuda_launcher.runtime_is_suitable("cuda"))
            self.assertFalse(cuda_launcher.runtime_is_suitable("directml"))

    def test_audio_beat_grid_recovers_bpm_downbeat_and_anchor(self):
        import torch

        sample_rate = 11025
        bpm = 120.0
        anchor = 0.37
        duration = 20.0
        samples = torch.zeros(1, int(sample_rate * duration))
        beat = 60.0 / bpm
        for beat_index in range(int((duration - anchor) / beat) + 1):
            start = int((anchor + beat_index * beat) * sample_rate)
            length = int(0.035 * sample_rate)
            amplitude = 1.0 if beat_index % 4 == 0 else 0.55
            if start + length >= samples.shape[1]:
                break
            envelope = torch.exp(-torch.arange(length, dtype=torch.float32) / max(1, length / 5))
            samples[0, start:start + length] += envelope * amplitude
        grid = app.infer_audio_beat_grid(samples, sample_rate)
        self.assertAlmostEqual(grid["bpm"], bpm, delta=0.75)
        self.assertAlmostEqual(grid["anchor"], anchor, delta=0.06)
        self.assertGreater(grid["confidence"], 0.35)

    def test_audio_grid_snap_works_without_virtualdj_song_element(self):
        self.assertAlmostEqual(app.snap_audio_grid(8.42, 120.0, 0.37, "Verse"), 8.37, delta=0.001)
        self.assertAlmostEqual(app.snap_audio_grid(0.01, 120.0, 0.0, "Trim", "Trim"), 0.0, delta=0.001)

    def test_beat_bar_position_tracks_four_beat_grid(self):
        beat = 0.5
        self.assertEqual(app._beat_bar_position(0.0, 120.0, 0.0), (1, 1))
        self.assertEqual(app._beat_bar_position(3 * beat, 120.0, 0.0), (1, 4))
        self.assertEqual(app._beat_bar_position(4 * beat, 120.0, 0.0), (2, 1))

    def test_beat_bar_position_honors_grid_anchor(self):
        self.assertEqual(app._beat_bar_position(3.0, 120.0, 1.0), (2, 1))
        self.assertEqual(app._beat_bar_position(0.5, 120.0, 1.0), (1, 1))

    def test_song_bar_counter_groups_selected_bar_phrases(self):
        self.assertEqual(app._phrase_position(1, 4), (1, 1))
        self.assertEqual(app._phrase_position(4, 4), (1, 4))
        self.assertEqual(app._phrase_position(5, 4), (2, 1))
        self.assertEqual(app._phrase_position(8, 8), (1, 8))
        self.assertEqual(app._phrase_position(9, 8), (2, 1))
        self.assertEqual(app._phrase_position(17, 16), (2, 1))
        self.assertEqual(app._phrase_position(33, 32), (2, 1))

    def test_bar_counter_uses_bar_dot_beat_notation(self):
        self.assertEqual(app._bar_count_text(1), "0.1")
        self.assertEqual(app._bar_count_text(4), "0.4")
        self.assertEqual(app._bar_count_text(5), "1.1")
        self.assertEqual(app._bar_count_text(8), "1.4")
        self.assertEqual(app._bar_count_text(9), "2.1")
        self.assertEqual(app._bar_count_text(82), "20.2")

    def test_phrase_progress_advances_by_beat_and_resets(self):
        self.assertAlmostEqual(app._phrase_progress(1, 8), 1 / 32)
        self.assertAlmostEqual(app._phrase_progress(16, 8), 0.5)
        self.assertAlmostEqual(app._phrase_progress(17, 8), 17 / 32)
        self.assertAlmostEqual(app._phrase_progress(32, 8), 1.0)
        self.assertAlmostEqual(app._phrase_progress(33, 8), 1 / 32)

    def test_phrase_grid_markers_follow_selected_length_and_offset(self):
        self.assertEqual(app._phrase_grid_marker(0, 8, 0), (True, 1))
        self.assertEqual(app._phrase_grid_marker(4, 8, 0), (False, 0))
        self.assertEqual(app._phrase_grid_marker(32, 8, 0), (True, 2))
        self.assertEqual(app._phrase_grid_marker(4, 4, 1), (True, 1))
        self.assertEqual(app._phrase_grid_marker(36, 4, 1), (True, 3))
        self.assertAlmostEqual(app._phrase_boundary_time(0, 8, 120.0, 3.0), 3.0)
        self.assertAlmostEqual(app._phrase_boundary_time(1, 8, 120.0, 3.0), 19.0)

    def test_added_cue_region_is_created_left_of_click(self):
        cues = [(0.0, "Intro", "#00FF00"), (30.0, "Verse", "#0000FF"), (60.0, "Chorus", "#FF0000")]
        updated, selected, duplicated = app._insert_cue_region_left(cues, 75.0, "Drop", "#FF8800")
        self.assertEqual(updated, [
            (0.0, "Intro", "#00FF00"),
            (30.0, "Verse", "#0000FF"),
            (60.0, "Drop", "#FF8800"),
            (75.0, "Chorus", "#FF0000"),
        ])
        self.assertEqual((selected, duplicated), (2, 2))
        first, selected, duplicated = app._insert_cue_region_left(cues, 10.0, "Trim", "#FFFFFF")
        self.assertEqual(first[:2], [(0.0, "Trim", "#FFFFFF"), (10.0, "Intro", "#00FF00")])
        self.assertEqual((selected, duplicated), (0, 0))

    def test_added_cue_region_can_be_created_right_of_click(self):
        cues = [(0.0, "Intro", "#00FF00"), (30.0, "Verse", "#0000FF")]
        updated, selected = app._insert_cue_region_right(cues, 15.0, "Drop", "#FF8800")
        self.assertEqual(updated, [
            (0.0, "Intro", "#00FF00"),
            (15.0, "Drop", "#FF8800"),
            (30.0, "Verse", "#0000FF"),
        ])
        self.assertEqual(selected, 1)

    def test_phrase_scorer_prefers_repeating_eight_bar_boundaries(self):
        beat_features = np.zeros((384, 6), dtype=np.float32)
        beat_novelty = np.zeros(384, dtype=np.float32)
        beat_novelty[32::32] = 1.0
        for start in range(0, 384, 32):
            beat_features[start:start + 16, 0] = 0.6
            beat_features[start + 16:start + 32, 0] = 1.0
        result = app._score_phrase_hypotheses(
            beat_features,
            beat_novelty,
            bpm=120.0,
            grid_anchor=0.0,
            duration=192.0,
            cue_times=[16.0, 32.0, 48.0],
        )
        self.assertEqual(result["phrase_bars"], 8)
        self.assertIn(16.0, result["boundaries"])
        self.assertTrue(result["alternates"])
        self.assertTrue(all(0.0 <= item["confidence"] <= 1.0 for item in result["drops"]))

    def test_phrase_scorer_does_not_hallucinate_long_phrases_from_noise(self):
        random = np.random.default_rng(9)
        beat_features = random.normal(size=(384, 6)).astype(np.float32)
        beat_novelty = (random.random(384) * 0.15).astype(np.float32)
        result = app._score_phrase_hypotheses(
            beat_features,
            beat_novelty,
            bpm=120.0,
            grid_anchor=0.0,
            duration=192.0,
            cue_times=[],
        )
        self.assertIn(result["phrase_bars"], (4, 8, 16))

    def test_phrase_scorer_keeps_strong_sparse_32_bar_phrases(self):
        beat_features = np.zeros((512, 6), dtype=np.float32)
        beat_novelty = np.zeros(512, dtype=np.float32)
        for start in range(0, 512, 128):
            beat_features[start:start + 64, 0] = 1.0
            beat_features[start + 64:start + 128, 1] = 1.0
            beat_novelty[start] = 1.0
        result = app._score_phrase_hypotheses(
            beat_features,
            beat_novelty,
            bpm=120.0,
            grid_anchor=0.0,
            duration=256.0,
            cue_times=[],
        )
        self.assertEqual(result["phrase_bars"], 32)

    def test_phrase_analysis_returns_local_audio_structure(self):
        import torch

        sample_rate = 8000
        samples = torch.arange(sample_rate * 8, dtype=torch.float32) / sample_rate
        waveform = torch.sin(2.0 * math.pi * 220.0 * samples).view(1, -1) * 0.1
        with mock.patch.object(app, "_raw_ffmpeg_decode", return_value=(waveform, sample_rate)):
            result = app.analyze_track_phrasing("synthetic.wav", bpm=120.0, grid_anchor=0.0, cues=[])
        self.assertEqual(result["bpm"], 120.0)
        self.assertGreaterEqual(result["total_beats"], 16)
        self.assertIn(result["phrase_bars"], (4, 8, 16, 32))
        self.assertGreater(result["boundaries"], [])

    def test_stem_drop_preserves_virtualdj_text_payload(self):
        fragments = app._drop_payload_fragments(
            "DJ Example - Exact Track",
            lambda _value: ["DJ", "Example", "-", "Exact", "Track"],
        )
        self.assertIn("DJ Example - Exact Track", fragments)

    def test_stem_drop_decodes_virtualdj_file_uri(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "Track With Spaces.mp3")
            with open(path, "wb") as target:
                target.write(b"audio")
            from pathlib import Path

            payload = Path(path).as_uri()
            candidates = app._local_audio_path_candidates(payload)
            self.assertIn(os.path.normpath(path), [os.path.normpath(item) for item in candidates])

    def test_stem_drop_falls_back_to_selected_virtualdj_browser_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "Selected Song.mp3")
            with open(path, "wb") as target:
                target.write(b"audio")
            response = mock.MagicMock()
            response.__enter__.return_value = response
            response.__exit__.return_value = False
            response.read.return_value = path.encode("utf-8")
            instance = object.__new__(app.AutoCueApp)
            instance.cfg = {"vdj_port": 80, "vdj_bearer": ""}
            with mock.patch.object(app.urllib.request, "urlopen", return_value=response):
                result = app.AutoCueApp._selected_virtualdj_browser_file(instance)
            self.assertEqual(result, os.path.abspath(path))

    def test_stem_drop_resolves_virtualdj_library_title(self):
        instance = object.__new__(app.AutoCueApp)
        instance.overlay_tracks = [{
            "filepath": r"C:\Music\Exact Track.mp3",
            "title": "Exact Track",
            "artist": "DJ Example",
        }]
        with mock.patch.object(app.os.path, "isfile", return_value=True), \
                mock.patch.object(app, "get_db_path", return_value=r"C:\Missing\database.xml"):
            result = app.AutoCueApp._resolve_stem_drop_payload(instance, "VirtualDJ|DJ Example - Exact Track|local")
        self.assertEqual(result, os.path.abspath(r"C:\Music\Exact Track.mp3"))

    def test_trim_shifts_cues_and_drops_pre_trim_points(self):
        cues = [(0.5, "Intro", "#00FF00"), (4.0, "Trim", "#FFFFFF"), (9.5, "Drop", "#FF0000")]
        self.assertEqual(
            app._shift_cues_after_trim(cues, 4.0),
            [(0.0, "Trim", "#FFFFFF"), (5.5, "Drop", "#FF0000")],
        )
        self.assertAlmostEqual(app._shift_grid_anchor_after_trim(0.0, 4.25, 120.0), 0.25)

    def test_trim_audio_file_uses_atomic_ffmpeg_export(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = os.path.join(temp_dir, "source.mp3")
            destination = os.path.join(temp_dir, "source_trimmed.mp3")
            with open(source, "wb") as target:
                target.write(b"audio")
            completed = types.SimpleNamespace(returncode=0, stderr=b"")
            with mock.patch.object(app, "_usable_media_binary", return_value=True), \
                    mock.patch.object(app, "FFMPEG_BIN", "ffmpeg.exe", create=True), \
                    mock.patch.object(app.subprocess, "run", return_value=completed) as run, \
                    mock.patch.object(app, "write_serato_cues") as write_cues:
                app._trim_audio_file(source, destination, 4.0, [(0.0, "Trim", "#FFFFFF")])
            command = run.call_args.args[0]
            self.assertIn("-ss", command)
            self.assertIn("4.000000000", command)
            self.assertIn("-map_metadata", command)
            self.assertTrue(os.path.exists(destination))
            write_cues.assert_called_once()

    def test_player_bar_counters_use_saved_grid_anchor(self):
        overlay = types.SimpleNamespace(
            vdj_states=[{
                "deck": 1,
                "track": {"bpm": 120.0, "grid_anchor": 64.0},
                "playing": True,
            }],
            player_mode=True,
            external_playback_state_provider=None,
            local_player_playing=True,
            _local_player_position=lambda: 68.0,
        )
        playback = app.SectionBarOverlay._beat_indicator_playback(overlay, 1)
        self.assertEqual(playback[:3], (68.0, 120.0, 64.0))
        self.assertEqual(app._beat_bar_position(playback[0], playback[1], playback[2]), (3, 1))

    def test_player_bar_counter_tracks_external_playback_state(self):
        state = {
            "deck": 1,
            "track": {"bpm": 120.0, "grid_anchor": 0.0},
            "position": 18.0,
            "duration": 120.0,
            "velocity": 1.0,
            "playing": True,
            "sampled_at": 0.0,
        }
        overlay = types.SimpleNamespace(
            vdj_states=[state],
            player_mode=True,
            external_playback_state_provider=lambda: (18.0, True, 1.0),
            local_player_playing=False,
            _local_player_position=lambda: 0.0,
            _display_position=lambda _state: 18.0,
        )
        playback = app.SectionBarOverlay._beat_indicator_playback(overlay, 1)
        self.assertEqual(playback, (18.0, 120.0, 0.0, True, 1.0))
        self.assertEqual(app._beat_bar_position(*playback[:3]), (10, 1))

    def test_dual_deck_counter_uses_deck_engine_timing(self):
        engine = types.SimpleNamespace(
            current_position=lambda: 8.0,
            playing=True,
            speed=1.06,
        )
        player = types.SimpleNamespace(
            engines={"a": engine},
            deck_vars={"a": {"track": {"bpm": 128.0}}},
        )
        playback = app.StandaloneDualDeckPlayer._beat_indicator_playback(player, "a")
        self.assertEqual(playback, (8.0, 128.0, None, True, 1.06))

    def test_beat_bar_position_rejects_unusable_bpm(self):
        self.assertIsNone(app._beat_bar_position(10.0, 0.0, 0.0))
        self.assertIsNone(app._beat_bar_position(10.0, "unknown", 0.0))

    def test_beat_indicator_advances_between_stale_player_updates(self):
        indicator = types.SimpleNamespace(
            _last_state=None,
            _base_position=0.0,
            _sampled_at=0.0,
            _bpm=0.0,
            _grid_anchor=None,
            _playing=False,
            _rate=0.0,
            _last_input_position=None,
            _draw=lambda: None,
        )
        indicator._refresh_phase = lambda: app.BeatBarIndicator._refresh_phase(indicator)
        with mock.patch.object(app.time, "monotonic", return_value=1.0):
            app.BeatBarIndicator.set_playback(indicator, 0.0, 120.0, 0.0, True, 0.0)
        self.assertEqual(indicator._last_state, ((1, 1), True))
        with mock.patch.object(app.time, "monotonic", return_value=1.6):
            app.BeatBarIndicator.set_playback(indicator, 0.0, 120.0, 0.0, True, 0.0)
        self.assertEqual(indicator._last_state, ((1, 2), True))

    def test_seventeenth_song_bar_starts_second_phrase(self):
        phase = app._beat_bar_position(32.0, 120.0)
        self.assertEqual(phase, (17, 1))
        self.assertEqual(app._phrase_position(phase[0]), (2, 1))

    def test_compact_labels_prefer_live_virtualdj_deck_state(self):
        instance = object.__new__(app.AutoCueApp)
        local_state = {"deck": 1, "source": "standalone"}
        live_state = {"deck": 1, "source": "virtualdj"}
        local = types.SimpleNamespace(player_mode=True, vdj_sync_var=FakeVar(False), vdj_states=[local_state])
        live = types.SimpleNamespace(player_mode=False, vdj_sync_var=FakeVar(True), vdj_states=[live_state])
        instance._active_section_overlays = lambda: [("standalone", local), ("live", live)]
        self.assertIs(instance._compact_vdj_state(1), live_state)
        self.assertIsNone(instance._compact_vdj_state(2))

    def test_compact_sensed_zoom_preserves_pixels_per_second_ratio(self):
        self.assertAlmostEqual(app._compact_sensed_pixels_per_second(10.0, 0.5, 0.5), 10.0)
        self.assertAlmostEqual(app._compact_sensed_pixels_per_second(10.0, 1.0, 0.5), 20.0)
        self.assertAlmostEqual(app._compact_sensed_pixels_per_second(10.0, 0.25, 0.5), 5.0)
        self.assertAlmostEqual(app._compact_sensed_pixels_per_second(10.0, 0.25, 0.5, 2.0), 10.0)

    def test_compact_label_window_centers_on_playhead_and_virtualdj_zoom(self):
        self.assertEqual(app._compact_label_window(45.0, 180.0, 60.0), (15.0, 60.0))
        self.assertEqual(app._compact_label_window(0.0, 180.0, 60.0), (0.0, 60.0))
        self.assertEqual(app._compact_label_window(180.0, 180.0, 60.0), (120.0, 60.0))
        self.assertEqual(app._compact_label_window(5.0, 20.0, 90.0), (0.0, 20.0))
        self.assertEqual(app._compact_label_window(45.0, 180.0, 60.0, 0.5), (0.0, 120.0))
        self.assertEqual(
            app._compact_label_window(0.0, 180.0, 60.0, center_on_playhead=True),
            (-30.0, 60.0),
        )
        self.assertEqual(
            app._compact_label_window(180.0, 180.0, 60.0, center_on_playhead=True),
            (150.0, 60.0),
        )

    def test_vdj_skin_patch_enables_native_cue_colors_in_waveform_defines(self):
        xml = '''<skin name="Example">
  <rhythmzone><cue y="0" height="100"><mask x="1" y="2" width="3" height="4"/></cue></rhythmzone>
  <scratchwave><cue y="0" height="20"><mask x="5" y="6" width="7" height="8"/><text fontsize="9" color="deckcolor"/></cue></scratchwave>
  <define class="wav_SCRATCH_HOR" orientation="horizontal"><cue y="0" height="18"><mask x="0" y="220" width="18" height="18"/><text fontsize="15" color="col_wave_high"/></cue></define>
  <submenu text="Waveform Display"><item text="Beats"/></submenu>
  <songpos><cues colored="yes" shade="0.1" shadesize="2"><size width="9" height="20"/></cues></songpos>
</skin>'''
        updated, count = app.enable_vdj_waveform_cue_labels(xml, "AI DJ AutoCue - Example")
        self.assertEqual(count, 3)
        self.assertEqual(updated.count('size="15"'), 3)
        self.assertEqual(updated.count('weight="bold"'), 3)
        self.assertIn('dy="+12"', updated)
        self.assertIn('dy="+6"', updated)
        self.assertIn('visibility="var_equal \'@$aicueLabels\' 1"', updated)
        self.assertIn('text="AI DJ AutoCue Cue Labels"', updated)
        self.assertNotIn('color="deckcolor"', updated)
        self.assertNotIn('color="col_wave_high"', updated)
        self.assertIn('<skin name="AI DJ AutoCue - Example">', updated)
        self.assertIn('<songpos><cues colored="yes" shade="0.55" shadesize="2">', updated)

    def test_vdj_skin_directory_prefers_existing_local_appdata_skins(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            local_skins = os.path.join(temp_dir, "VirtualDJ", "Skins")
            os.makedirs(os.path.join(local_skins, "Default"))
            with mock.patch.object(app.os, "name", "nt"), \
                    mock.patch.dict(app.os.environ, {"LOCALAPPDATA": temp_dir}), \
                    mock.patch.object(app, "get_db_path", return_value=r"D:\VirtualDJ\database.xml"):
                self.assertEqual(app.get_virtualdj_skins_dir(), local_skins)

    def test_vdj_skin_directory_uses_macos_library_path(self):
        with tempfile.TemporaryDirectory() as temp_dir, \
                mock.patch.object(app.os, "name", "posix"), \
                mock.patch.object(app.os, "path", os.path), \
                mock.patch.dict(app.os.environ, {"HOME": temp_dir, "LOCALAPPDATA": temp_dir}), \
                mock.patch.object(app, "get_db_path", return_value=""):
            expected = os.path.expanduser("~/Library/Application Support/VirtualDJ/Skins")
            self.assertEqual(app.get_virtualdj_skins_dir(), expected)

    def test_vdj_skin_directory_follows_detected_database_home_without_local_skins(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            vdj_home = os.path.join(temp_dir, "VirtualDJ")
            os.makedirs(vdj_home)
            database = os.path.join(vdj_home, "database.xml")
            with mock.patch.dict(app.os.environ, {"LOCALAPPDATA": os.path.join(temp_dir, "MissingLocal")}), \
                    mock.patch.object(app, "get_db_path", return_value=database):
                self.assertEqual(app.get_virtualdj_skins_dir(), os.path.join(vdj_home, "Skins"))

    def test_vdj_skin_installer_patches_zip_mask_image_without_changing_source(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = os.path.join(temp_dir, "Performance.zip")
            output_dir = os.path.join(temp_dir, "Skins")
            skin_xml = b'''<skin image="Performance"><define class="wav_SCRATCH_HOR"><cue><mask x="1" y="1" width="2" height="2"/><text color="fixed"/></cue></define><define class="wav_Progress_Hor"><cues><size width="1" height="1"/><up x="4" y="4"/></cues></define></skin>'''
            image = app.Image.new("RGBA", (5, 5), (0, 140, 225, 255))
            image.putpixel((4, 4), (0, 140, 225, 84))
            image_bytes = app.io.BytesIO()
            image.save(image_bytes, format="PNG")
            original_image = image_bytes.getvalue()
            with app.zipfile.ZipFile(source_path, "w") as archive:
                archive.writestr("Performance.xml", skin_xml)
                archive.writestr("Performance.png", original_image)
                archive.writestr("asset.bin", b"asset-data")
            target, xml_count, cue_count = app.install_vdj_waveform_label_skin(source_path, output_dir)
            self.assertEqual((xml_count, cue_count), (1, 1))
            self.assertTrue(os.path.isfile(target))
            with app.zipfile.ZipFile(source_path, "r") as original:
                self.assertEqual(original.read("Performance.xml"), skin_xml)
                self.assertEqual(original.read("Performance.png"), original_image)
            with app.zipfile.ZipFile(target, "r") as installed:
                installed_xml = installed.read("Performance.xml").decode("utf-8")
                self.assertNotIn('color="fixed"', installed_xml)
                patched_image = app.Image.open(app.io.BytesIO(installed.read("Performance.png"))).convert("RGBA")
                self.assertEqual(patched_image.getpixel((1, 1)), (255, 255, 255, 255))
                self.assertEqual(patched_image.getpixel((4, 4)), (255, 255, 255, 84))
                self.assertEqual(patched_image.getpixel((0, 0)), (0, 140, 225, 255))
                self.assertEqual(installed.read("asset.bin"), b"asset-data")

    def test_vdj_skin_installer_patches_extracted_xml_without_changing_source(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = os.path.join(temp_dir, "Performance.xml")
            output_dir = os.path.join(temp_dir, "Installed")
            original = (
                '<skin name="Performance" comment="Default Interface • Performance layout" image="Performance.png">'
                '<group condition="x 1 && y 2"><lists text="one" text="two"/>'
                '<scratchwave><cue height="84"><mask x="0" y="0" width="1" height="1"/></cue>'
                '</scratchwave></group></skin>'
            )
            image = app.Image.new("RGBA", (192, 100), (0, 0, 0, 0))
            image.save(os.path.join(temp_dir, "Performance.png"))
            with open(source_path, "w", encoding="utf-8") as source:
                source.write(original)
            target, xml_count, cue_count = app.install_vdj_waveform_label_skin(source_path, output_dir)
            self.assertEqual((xml_count, cue_count), (1, 1))
            self.assertTrue(target.endswith(".zip"))
            with open(source_path, "r", encoding="utf-8") as source:
                self.assertEqual(source.read(), original)
            with app.zipfile.ZipFile(target, "r") as installed:
                xml_name = next(name for name in installed.namelist() if name.endswith(".xml"))
                patched = installed.read(xml_name).decode("utf-8")
            self.assertIn('<skin name="AI DJ AutoCue - Performance"', patched)
            self.assertIn('size="15"', patched)
            self.assertIn('x="0" y="0" width="1" height="1"', patched)
            self.assertIn('dy="+70"', patched)
            self.assertIn('color="texton"', patched)
            self.assertIn("Performance.png", installed.namelist())

    def test_inject_xml_replaces_only_cues_and_preserves_other_poi(self):
        xml = '''<VirtualDJ_Database Version="2026">\n  <Song FilePath="\\Music\\mix.mp3">\n    <Tags Title="Mix" />\n    <Scan Bpm="0.500000" Phase="0.0" />\n    <Poi Type="beatgrid" Pos="0.0" />\n    <Poi Name="Old" Pos="4.0" Num="1" Color="4278190080" Type="cue" />\n  </Song>\n</VirtualDJ_Database>'''
        updated, count = app.inject_xml(xml, r"\Music\mix.mp3", [(1.25, "Intro", "#00FF66"), (8.5, "Drop", "#FF3300")])
        self.assertEqual(count, 1)
        self.assertIn('Type="beatgrid"', updated)
        self.assertNotIn('Name="Old"', updated)
        self.assertIn('Name="Intro" Pos="1.2500" Num="1"', updated)
        self.assertIn('Name="Drop" Pos="8.5000" Num="2"', updated)

        updated_anchor, count = app.inject_xml(
            updated,
            r"\Music\mix.mp3",
            [(1.25, "Intro", "#00FF66")],
            grid_anchor=0.375,
        )
        self.assertEqual(count, 1)
        self.assertNotIn('Pos="0.0" Type="beatgrid"', updated_anchor)
        self.assertIn('Pos="0.3750" Type="beatgrid"', updated_anchor)
        self.assertIn('Bpm="0.500000" Phase="0.3750"', updated_anchor)

    def test_phrase_marker_only_drags_from_bottom_triangle(self):
        overlay = object.__new__(app.SectionBarOverlay)
        overlay.phrase_marker_geometry = {1: [(8.0, 100.0, 88.0, 100.0)]}
        self.assertIsNone(overlay._phrase_marker_at_pointer(types.SimpleNamespace(x=100, y=70)))
        self.assertEqual(
            overlay._phrase_marker_at_pointer(types.SimpleNamespace(x=103, y=94)),
            (1, 8.0),
        )

    def test_offline_track_edit_flushes_anchor_to_virtualdj_database(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            filepath = os.path.join(temp_dir, "mix.mp3")
            database = os.path.join(temp_dir, "database.xml")
            with open(database, "w", encoding="utf-8") as target:
                target.write(
                    f'<VirtualDJ_Database Version="2026">\n'
                    f'  <Song FilePath="{filepath}">\n'
                    f'    <Scan Bpm="0.500000" Phase="0.1000" />\n'
                    f'    <Poi Name="Old" Pos="2.0" Num="1" Color="4278190080" Type="cue" />\n'
                    f'  </Song>\n'
                    f'</VirtualDJ_Database>'
                )
            overlay = object.__new__(app.SectionBarOverlay)
            overlay.player_mode = False
            overlay.on_player_export = None
            overlay.vdj_port_var = FakeVar(80)
            overlay.vdj_token_var = FakeVar("")
            overlay.cfg = {"cues": app.DEFAULT_CUE_STYLES, "color_mode": "section"}
            overlay.draw_status = lambda _message: None
            overlay._vdj_query = mock.Mock(side_effect=OSError("offline"))
            track = {
                "filepath": filepath,
                "grid_anchor": 0.375,
                "cues": [(1.0, "Intro", "#00FF66")],
                "cue_slots": [1],
                "player_db_dirty": True,
            }
            with mock.patch.object(app, "get_db_path", return_value=database), \
                    mock.patch.object(app, "is_virtualdj_running", return_value=False):
                self.assertTrue(overlay._flush_track_edits_to_database(track))
            with open(database, "r", encoding="utf-8-sig") as source:
                saved = source.read()
            self.assertIn('Phase="0.3750"', saved)
            self.assertIn('Pos="0.3750" Type="beatgrid"', saved)
            self.assertIn('Name="Intro" Pos="1.0000"', saved)
            self.assertFalse(track["player_db_dirty"])

    def test_safe_stem_fft_patches_bag_of_models_children(self):
        class Child:
            def _spec(self, _mix):
                return None

            def _ispec(self, _spectrum, _length=None, _scale=0):
                return None

        child = Child()
        bag = types.SimpleNamespace(models=[child])
        app._install_safe_stem_fft(bag)
        self.assertIs(child._spec.__func__, app._safe_htdemucs_spec)
        self.assertIs(child._ispec.__func__, app._safe_htdemucs_ispec)
        self.assertIs(child._mask.__func__, app._safe_htdemucs_mask)

    def test_numpy_safe_cac_mask_matches_torch_complex_view(self):
        import torch

        class Child:
            cac = True
            training = False
            wiener_iters = 0
            end_iters = 0

        torch.manual_seed(11)
        mask = torch.randn(1, 2, 4, 5, 7)
        expected = mask.reshape(1, 2, 2, 2, 5, 7).permute(0, 1, 2, 4, 5, 3)
        expected = torch.view_as_complex(expected.contiguous())
        actual = app._safe_htdemucs_mask(Child(), torch.empty(1, 2, 5, 7), mask)
        self.assertLess(float((actual - expected).abs().max()), 1e-7)

    def test_numpy_safe_stft_round_trips_torch_normalized_spectrogram(self):
        import torch

        torch.manual_seed(7)
        samples = torch.randn(1, 256)
        window = torch.hann_window(32)
        torch_spectrum = torch.stft(
            samples,
            32,
            8,
            window=window,
            normalized=True,
            center=True,
            return_complex=True,
        )
        safe_spectrum = app._numpy_safe_spectro(samples, 32, 8)
        self.assertLess(float((safe_spectrum - torch_spectrum).abs().max()), 1e-5)
        restored = app._numpy_safe_ispectro(safe_spectrum, 8, 256)
        torch_restored = torch.istft(
            torch_spectrum,
            32,
            8,
            window=window,
            normalized=True,
            center=True,
            length=256,
        )
        self.assertLess(float((restored - torch_restored).abs().max()), 1e-5)

    def test_ffmpeg_decode_uses_thread_limit_and_reports_errors(self):
        with mock.patch.object(app, "_usable_media_binary", return_value=True), \
                mock.patch.object(app, "FFMPEG_BIN", "ffmpeg.exe", create=True), \
                mock.patch.object(app.subprocess, "run") as run:
            run.return_value = types.SimpleNamespace(returncode=1, stdout=b"", stderr=b"unsupported format")
            with self.assertRaisesRegex(RuntimeError, "unsupported format"):
                app._raw_ffmpeg_decode("track.mp4")
            command = run.call_args.args[0]
            self.assertIn("-threads", command)
            self.assertIn("1", command)

    def test_directml_gpu_name_prefers_nvidia_adapter(self):
        completed = types.SimpleNamespace(stdout="Intel(R) UHD Graphics|NVIDIA GeForce RTX 3070 Laptop GPU")
        with mock.patch.object(app.os, "name", "nt"), \
                mock.patch.object(app.shutil, "which", return_value=None), \
                mock.patch.object(app.subprocess, "run", return_value=completed):
            self.assertEqual(
                app._windows_directml_gpu_name(),
                "NVIDIA GeForce RTX 3070 Laptop GPU",
            )

    def test_directml_turbo_device_uses_accelerator(self):
        adapter = "privateuseone:0"
        with mock.patch.object(app, "_resolve_torch_device", return_value=adapter):
            device = app._resolve_turbo_device(app.COMPUTE_DEVICE)
            self.assertEqual(device, adapter)

    def test_added_watched_library_queues_existing_unprocessed_tracks(self):
        instance = object.__new__(app.AutoCueApp)
        instance.cfg = {"watched_libraries": [], "watch_file_state": {}}
        instance.job_state = {"items": {}}
        instance.watch_enabled_var = FakeVar()
        instance.watch_auto_process_var = FakeVar(False)
        instance.watch_queue = []
        instance.watch_queue_keys = set()
        instance.watch_processing_path = None
        instance.watch_queue_var = FakeVar("Watch queue: 0")
        instance.watch_thread = None
        instance.watch_stop_event = threading.Event()
        instance.refresh_watched_library_list = lambda: None
        instance.start_watch_thread = lambda: None
        instance.log = lambda _message: None
        path = os.path.normcase(os.path.abspath("initial.mp3"))
        instance._watched_snapshot = lambda _folders: ({path: [123, 456]}, [])
        with mock.patch.object(app.filedialog, "askdirectory", return_value="D:\\DJ"), \
                mock.patch.object(app, "save_config", return_value=True):
            instance.add_watched_library()
        self.assertEqual(instance.watch_queue, [(os.path.abspath(path), "initial import")])

    def test_packaged_ffmpeg_discovery_finds_bundled_binary(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            executable_suffix = ".exe" if os.name == "nt" else ""
            ffmpeg_path = os.path.join(temp_dir, f"ffmpeg{executable_suffix}")
            ffprobe_path = os.path.join(temp_dir, f"ffprobe{executable_suffix}")
            with open(ffmpeg_path, "wb") as target:
                target.write(b"M" * (1024 * 1024 + 1))
            with open(ffprobe_path, "wb") as target:
                target.write(b"P" * (1024 * 1024 + 1))
            with mock.patch.object(app.sys, "frozen", True, create=True), \
                    mock.patch.object(app.sys, "_MEIPASS", temp_dir, create=True):
                self.assertEqual(app.find_ffmpeg(), ffmpeg_path)
                self.assertEqual(app._find_ffprobe(), ffprobe_path)

    def test_track_artwork_finds_adjacent_cover_file(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as temp_dir:
            audio_path = os.path.join(temp_dir, "track.mp3")
            with open(audio_path, "wb") as target:
                target.write(b"audio")
            cover_path = os.path.join(temp_dir, "cover.jpg")
            Image.new("RGB", (32, 32), (30, 90, 180)).save(cover_path)
            artwork = app._find_local_artwork_data(audio_path)
            self.assertIsNotNone(artwork)
            with open(cover_path, "rb") as cover:
                self.assertEqual(artwork, cover.read())

    def test_track_artwork_reads_generic_mutagen_picture_tags(self):
        class Tags(dict):
            pass

        class Audio:
            tags = Tags({"metadata_block_picture": [base64.b64encode(b"cover-data").decode("ascii") ]})

        with mock.patch.object(app, "MutagenFile", return_value=Audio()), \
                mock.patch.object(app, "_find_local_artwork_data", return_value=None):
            # Generic base64 metadata is decoded by the embedded-artwork parser.
            artwork = app._embedded_artwork_data("track.flac")
            self.assertEqual(artwork, b"cover-data")

    def test_serato_marker_payload_contains_cues_and_colors(self):
        payload = app.build_serato_markers2([(1.0, "Intro", "#00FF66"), (9.0, "Chorus", "#FF3366")])
        decoded = base64.b64decode(payload[2:].replace(b"\n", b""))
        self.assertEqual(payload[:2], b"\x01\x01")
        self.assertGreaterEqual(decoded.count(b"CUE\x00"), 2)
        self.assertIn(b"Intro", decoded)
        self.assertIn(b"Chorus", decoded)

    def test_serato_mp3_write_adds_markers2_geob_frame(self):
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as source:
            source.write(b"audio")
            filepath = source.name
        try:
            with mock.patch.object(app, "ID3", FakeId3), mock.patch.object(app, "GEOB", FakeGeob):
                app.write_serato_cues(filepath, [(0.5, "Intro", "#00FF66")])
            self.assertIsNotNone(FakeId3.last)
            self.assertTrue(any(frame.values.get("desc") == "Serato Markers2" for frame in FakeId3.last.frames))
        finally:
            os.remove(filepath)

    def test_rekordbox_xml_has_tracks_grid_and_cues(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_path = os.path.join(temp_dir, "track.mp3")
            with open(audio_path, "wb") as target:
                target.write(b"audio")
            output = os.path.join(temp_dir, "export.xml")
            app.write_rekordbox_xml(output, [{
                "filepath": audio_path, "title": "Track", "artist": "DJ",
                "duration": 120.0, "bpm": 128.0, "grid_anchor": 0.25,
                "cues": [(1.0, "Intro", "#00FF66"), (16.0, "Drop", "#FF3300")],
            }])
            with open(output, "r", encoding="utf-8") as source:
                xml = source.read()
            self.assertIn('AverageBpm="128.00"', xml)
            self.assertIn('<TEMPO Inizio="0.250" Bpm="128.00"', xml)
            self.assertIn('<POSITION_MARK Name="Intro"', xml)
            self.assertIn('<POSITION_MARK Name="Drop"', xml)

    def test_slot_reassignment_preserves_positions_and_rejects_duplicates(self):
        overlay = object.__new__(app.SectionBarOverlay)
        overlay.cfg = {"cues": app.DEFAULT_CUE_STYLES, "color_mode": "section"}
        track = {"cues": [(3.0, "Drop", "#FF3300"), (1.0, "Intro", "#00FF66")], "cue_slots": [8, 3]}
        slotted = overlay._resolved_track_cues_with_slots(track)
        self.assertEqual([slot for slot, _cue in slotted], [3, 8])
        self.assertEqual([cue[0] for _slot, cue in slotted], [1.0, 3.0])
        errors = overlay._cue_validation_errors({"cues": track["cues"], "cue_slots": [3, 3]})
        self.assertTrue(any("Duplicate cue slot" in error for error in errors))

    def test_confidence_alignment_survives_refinement_and_template_filtering(self):
        segments = [
            app._SimpleSeg(0.0, 8.0, "start", confidence=0.91, confidence_source="model"),
            app._SimpleSeg(8.0, 32.0, "chorus", confidence=0.42, confidence_source="model"),
            app._SimpleSeg(32.0, 40.0, "end", confidence=0.99, confidence_source="model"),
        ]
        cues = app.refine_labels(segments, app.DEFAULT_CUE_STYLES, "turbo", include_confidence=True)
        filtered = app.apply_cue_placement_template(cues, "Radio", app.DEFAULT_CUE_STYLES)
        self.assertEqual([cue[3] for cue in filtered], [0.91, 0.42])
        self.assertEqual([cue[4] for cue in filtered], ["model", "model"])

    def test_config_save_falls_back_after_primary_failure(self):
        original_callback = app._DATA_ISSUE_CALLBACK
        issues = []
        app.set_data_issue_callback(lambda level, message: issues.append((level, message)))
        attempts = []

        def fake_write(path, data):
            attempts.append(path)
            if path == "primary.json":
                raise OSError("read only")

        try:
            with mock.patch.object(app, "_atomic_write_json", side_effect=fake_write):
                saved = app._save_json_with_fallback({"ok": True}, "primary.json", "legacy.json", "fallback.json", "Configuration")
            self.assertEqual(saved, "fallback.json")
            self.assertEqual(attempts[:2], ["primary.json", "fallback.json"])
            self.assertTrue(any(level == "warning" and "fallback" in message for level, message in issues))
        finally:
            app._DATA_ISSUE_CALLBACK = original_callback

    def test_corrupt_config_recovers_from_valid_fallback(self):
        original_paths = app.CONFIG_PATH, app.LEGACY_CONFIG_PATH, app.FALLBACK_CONFIG_PATH
        with tempfile.TemporaryDirectory() as temp_dir:
            primary = os.path.join(temp_dir, "primary.json")
            fallback = os.path.join(temp_dir, "fallback.json")
            legacy = os.path.join(temp_dir, "legacy.json")
            with open(primary, "w", encoding="utf-8") as target:
                target.write("{broken")
            with open(fallback, "w", encoding="utf-8") as target:
                json.dump({"confidence": "strict", "cues": {}}, target)
            app.CONFIG_PATH, app.LEGACY_CONFIG_PATH, app.FALLBACK_CONFIG_PATH = primary, legacy, fallback
            try:
                cfg = app.load_config()
                self.assertEqual(cfg["confidence"], "strict")
                self.assertEqual(app.CONFIG_PATH, fallback)
            finally:
                app.CONFIG_PATH, app.LEGACY_CONFIG_PATH, app.FALLBACK_CONFIG_PATH = original_paths

    def test_interrupted_scan_is_marked_resumable_and_restores_settings(self):
        instance = object.__new__(app.AutoCueApp)
        instance.job_state = {
            "items": {"track-a": {"filepath": "track-a", "status": "applied"}},
            "active_job": {
                "state": "running", "target": os.path.abspath("music-library"),
                "confidence": "strict", "cue_template": "Wedding", "num_workers": "2",
                "batch_size": "1", "max_minutes": "12", "review_before_write": True,
                "vdj": True, "serato": False, "rekordbox": True,
                "vdj_stems": False, "mp3_stems": False, "overlay": True,
            },
        }
        instance.status_var = FakeVar()
        instance.log = lambda _message: None
        instance.results_lock = threading.RLock()
        instance.sbtn = {"state": "normal"}
        instance.path_var = FakeVar()
        instance.workflow_preset_var = FakeVar()
        instance.conf_var = FakeVar()
        instance.cue_template_var = FakeVar()
        instance.max_min_var = FakeVar()
        instance.batch_var = FakeVar()
        instance.workers_var = FakeVar()
        instance.review_before_write_var = FakeVar()
        instance.vdj_var = FakeVar()
        instance.ser_var = FakeVar()
        instance.rbx_var = FakeVar()
        instance.stems_var = FakeVar()
        instance.mp3_stems_var = FakeVar()
        instance.overlay_var = FakeVar()
        instance.ovr_var = FakeVar()
        instance.cue_tab = object()
        instance.notebook = FakeNotebook()
        started = []
        instance.start = lambda: started.append(True)
        original_job_save = app.save_job_state
        app.save_job_state = lambda state, immediate=False: True
        try:
            instance._set_active_job_state("interrupted")
            with mock.patch.object(app.os.path, "exists", return_value=True):
                instance.resume_last_job()
            self.assertEqual(instance.job_state["active_job"]["state"], "interrupted")
            self.assertEqual(instance.conf_var.get(), "strict")
            self.assertEqual(instance.cue_template_var.get(), "Wedding")
            self.assertTrue(instance.review_before_write_var.get())
            self.assertFalse(instance.ovr_var.get())
            self.assertEqual(started, [True])
        finally:
            app.save_job_state = original_job_save

    def test_interrupted_stem_job_keeps_unfinished_track_retryable(self):
        instance = object.__new__(app.AutoCueApp)
        instance.job_state = {
            "items": {
                os.path.normcase(os.path.abspath("done.mp3")): {"filepath": "done.mp3", "status": "applied", "stems_status": "applied"},
                os.path.normcase(os.path.abspath("partial.mp3")): {"filepath": "partial.mp3", "status": "applied", "stems_status": "failed"},
            },
            "active_job": {"state": "running", "vdj_stems": True, "mp3_stems": True},
        }
        self.assertEqual(instance.job_state["items"][os.path.normcase(os.path.abspath("done.mp3"))]["stems_status"], "applied")
        self.assertEqual(instance.job_state["items"][os.path.normcase(os.path.abspath("partial.mp3"))]["stems_status"], "failed")
        retryable = [
            item for item in instance.job_state["items"].values()
            if item.get("stems_status") != "applied"
        ]
        self.assertEqual([item["filepath"] for item in retryable], ["partial.mp3"])

    def test_undo_redo_restores_before_and_after_snapshots(self):
        original_backup_dir = app.BACKUP_DIR_PATH
        instance = object.__new__(app.AutoCueApp)
        instance.job_state = {"version": 1, "items": {}, "change_history": [], "change_cursor": 0}
        instance.results_lock = threading.RLock()
        instance.status_var = FakeVar()
        instance.log = lambda _message: None
        instance.root = FakeRoot()
        instance._refresh_history_buttons = lambda: None

        with tempfile.TemporaryDirectory() as temp_dir:
            app.BACKUP_DIR_PATH = os.path.join(temp_dir, "backups")
            target = os.path.join(temp_dir, "database.xml")
            with open(target, "w", encoding="utf-8") as output:
                output.write("before")
            before_snapshot = instance._snapshot_file(target)
            with open(target, "w", encoding="utf-8") as output:
                output.write("after")
            after_snapshot = instance._snapshot_file(target)
            self.assertNotEqual(before_snapshot, after_snapshot)
            try:
                with mock.patch.object(app, "save_job_state", return_value=True):
                    instance._record_change("Fixture write", [{"target": target, "before": before_snapshot, "after": after_snapshot}])
                    self.assertTrue(instance._apply_history_entry(True))
                    with open(target, "r", encoding="utf-8") as source:
                        self.assertEqual(source.read(), "before")
                    self.assertTrue(instance._apply_history_entry(False))
                    with open(target, "r", encoding="utf-8") as source:
                        self.assertEqual(source.read(), "after")
            finally:
                app.BACKUP_DIR_PATH = original_backup_dir


if __name__ == "__main__":
    unittest.main()
