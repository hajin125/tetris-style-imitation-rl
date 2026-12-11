"""Preview ordering, bounded effects and generated audio signal checks in Node."""
from pathlib import Path
import shutil
import subprocess

import pytest

NODE = shutil.which('node')
ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not NODE, reason='Node.js required for presentation checks')


def run_js(source):
    result = subprocess.run([NODE, '--input-type=module', '-e', source], cwd=ROOT,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_preview_includes_first_piece_only_before_start():
    run_js('''
        import assert from 'node:assert/strict';
        import {nextPreview} from './web/arena_visuals.mjs';
        const p = {piece: 2, next: [0, 3, 5, 1, 4]};
        assert.deepEqual(nextPreview(p, false), [2, 0, 3, 5, 1]);
        assert.deepEqual(nextPreview(p, true), [0, 3, 5, 1, 4]);
        assert.deepEqual(p.next, [0, 3, 5, 1, 4]);
    ''')


def test_audio_buffers_are_finite_audible_bounded_and_distinct():
    run_js('''
        import assert from 'node:assert/strict';
        import {synthesize} from './web/arena_audio.mjs';
        const signatures = new Set();
        for (const kind of ['drop','hold','move','rotate','count','go','clear','quad','spin','pc','combo','charge','ko']) {
            const s = synthesize(kind, 4);
            let peak = 0, power = 0, signed = 0;
            for (const v of s) { assert.ok(Number.isFinite(v)); peak = Math.max(peak,Math.abs(v)); power += v*v; signed += v; }
            assert.ok(peak > .05 && peak < .93, `${kind} peak ${peak}`);
            assert.ok(Math.sqrt(power/s.length) > .008, `${kind} is inaudible`);
            assert.ok(Math.abs(s[0]) < .00001 && Math.abs(s.at(-1)) < .002, `${kind} envelope clicks`);
            assert.ok(Math.abs(signed/s.length) < .025, `${kind} DC offset`);
            signatures.add(`${s.length}/${power.toFixed(3)}`);
        }
        assert.equal(signatures.size, 13);
    ''')


def test_effect_pool_is_bounded_and_reduced_motion_disables_particles():
    run_js('''
        import assert from 'node:assert/strict';
        import {ArenaEffects} from './web/arena_visuals.mjs';
        const preference = {matches:false};
        globalThis.matchMedia = () => preference;
        const ctx = new Proxy({}, {get: (o,k) => o[k] || (()=>{}), set: (o,k,v) => (o[k]=v,true)});
        const fx = new ArenaEffects({getContext:()=>ctx}, {style:{}});
        for (let i=0;i<100;i++) {
            fx.drop([[4,19]], [[4,0]], 0, 1);
            fx.clear({piece:2,lines:4,spin:'full',clear_rows:[0,1,2,3]},1);
        }
        assert.ok(fx.particles.length <= 160 && fx.beams.length <= 8 && fx.trails.length <= 24 && fx.rings.length <= 8);
        fx.render(1000);
        assert.equal(fx.particles.length + fx.beams.length + fx.trails.length + fx.rings.length, 0);
        fx.reset(); preference.matches = true;
        fx.drop([[4,19]], [[4,0]], 0, 1001);
        assert.equal(fx.particles.length, 0);
        fx.render(1020);
        assert.equal(fx.wrap.style.transform, '');
    ''')
