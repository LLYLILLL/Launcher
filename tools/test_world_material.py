"""생성된 두 셰이더의 표본 범위와 구형 지형 경로 보존을 검사한다.

빌드 후 python -B tools/test_world_material.py [생성 폴더] 로 실행한다.
"""
from pathlib import Path
import math
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import world_material as wm

FOLDER = Path(sys.argv.pop(1)) if len(sys.argv) > 1 else ROOT/'.local/work/renderer'

class WorldMaterials(unittest.TestCase):
    def test_generator(self):
        for name in ('open', 'fog'):
            old = (FOLDER / ('terrain_lattice_' + name + '.hlsl')).read_text('utf8')
            new = (FOLDER / ('world_' + name + '.hlsl')).read_text('utf8')
            self.assertEqual(wm.material(old), new)
            self.assertNotIn('worldMaterial(', old)
            self.assertNotIn('worldMaterial(', new.split('float spiceRelH(')[-1].split('\n}')[0])
            self.assertIn('T3Far.GetDimensions(width, height)', new)
            self.assertIn('T3Far.Load(int3(int2(i) + origin, 0))', new)
            self.assertIn('if (presence <= 0.0)', new)
            self.assertIn('rockW < 1.0', new)
            self.assertIn('if (sf.x > 0.0)', new)
            self.assertEqual(new.count('worldMaterial(p / '),41)
            with self.assertRaises(ValueError):
                wm.material(old.replace('wl[5] = 0.0;', 'wl[5] = 1.0;'))
        normal = (FOLDER/'ko_grid.hlsl').read_text('utf8')
        combined = (FOLDER/'world_grid.hlsl').read_text('utf8')
        self.assertEqual(wm.table(normal), combined)
        self.assertIn('float2 delta = right - left;', combined)

    def test_bounds(self):
        # 각 호출은 축마다 양의 상수로 나눈 뒤 평행 이동한다. 양 끝에서
        # 내부 지도의 유효 범위와 양쪽으로 32단위의 여유를 확인한다.
        for name in ('open','fog'):
            s = (FOLDER / ('world_' + name + '.hlsl')).read_text('utf8')
            samples = re.findall(r'worldMaterial\(p / ([\d.]+)(?: \+ ([\d.]+))?\)',s)
            self.assertEqual(len(samples),41)
            for edge in range(32,6913,32):
                span = math.ceil(edge / 3.6) + 128
                self.assertLessEqual(span,2048)
                for step,off in samples:
                    lo = math.floor(-32 / float(step) + float(off or 0)) + 64
                    hi = math.floor((edge + 32) / float(step) + float(off or 0)) + 64
                    self.assertGreaterEqual(lo,0)
                    self.assertLess(hi,span)
                    self.assertLess(hi+span,span*2)
            self.assertGreater(math.ceil(6944/3.6)+128,2048)

if __name__ == '__main__':
    unittest.main()
