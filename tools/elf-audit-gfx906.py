#!/usr/bin/env python3
"""Audit linked gfx906 AMDHSA ELFs inside a HIP binary for register spills, scratch bytes, and VGPR>128 cliffs."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import yaml

HOT_PREFIXES = (
    'gdn_step_norm_multi_kernel',
    'gdn_step_split_kernel',
    'gdn_state_replay_kernel',
    'gdn_out_norm_kernel',
    'gdn_rec_kernel',
    'gdn_rec_cols_kernel',
    'gdn_rec_cols_pipe_kernel',
    'bf16_f32_mmvf_rows_kernel',
    's_gemv_q8_split_kernel',
    'router_top10_wave_kernel',
    'gr_norm_split_fast_kernel',
    'gr_up_fast_kernel',
    'gr_down_split_kernel',
    'gr_down_finish_kernel',
    'native_mmvq_wave_kernel',
    'native_q8_0_wave_256_kernel',
    'native_gu_lds_kernel',
    'native_down_lds_kernel',
    'native_gu_fused_kernel',
    'native_gu_multi_kernel',
    'native_down_multi_kernel',
    'swiglu_q8_1_entries_kernel',
    'fetch_blobs_kernel',
    'copy_from_mapped_multi_kernel',
    'combine',
    'combine_k10_vec4',
    'argmax_rows_kernel',
    'row_top_prob_split_kernel',
    'attn_chunk_kernel',
    'attn_chunk_slots_kernel',
    'attn_chunk_rows_kernel',
    'attn_merge_kernel',
    'attn_merge_v2_kernel',
)


def resolve_tool(name: str, llvm_bin: Path | None) -> str:
    if llvm_bin is not None:
        cand = llvm_bin / name
        if cand.exists():
            return str(cand)
    found = shutil.which(name)
    if found:
        return found
    for prefix in ('/opt/rocm/llvm/bin', '/usr/lib/llvm-21/bin', '/usr/lib/llvm-20/bin', '/usr/lib/llvm-19/bin'):
        cand = Path(prefix) / name
        if cand.exists():
            return str(cand)
    raise RuntimeError(f'could not find {name}; pass --llvm-bin /path/to/llvm/bin')


def parse_sections(data: bytes):
    if data[:6] != b'\x7fELF\x02\x01':
        raise RuntimeError('expected little-endian ELF64')
    h = struct.unpack_from('<16sHHIQQQIHHHHHH', data)
    return [struct.unpack_from('<IIQQQQIIQQ', data, h[6] + i * h[11]) for i in range(h[12])], h


def main() -> int:
    ap = argparse.ArgumentParser(description='Static AMDHSA ELF spill & VGPR auditor for gfx906 HIP binaries.')
    ap.add_argument('--binary', type=Path, required=True, help='Path to compiled HIP executable (e.g. build/strata)')
    ap.add_argument('--out', type=Path, default=Path('./elf-audit-out'), help='Output directory for audit.json & hot-kernels.md')
    ap.add_argument('--llvm-bin', type=Path, default=None, help='Directory containing llvm-readelf and llvm-cxxfilt')
    ap.add_argument('--strict-all', action='store_true', help='Exit non-zero if ANY kernel has spills/private bytes')
    a = ap.parse_args()

    llvm_readelf = resolve_tool('llvm-readelf', a.llvm_bin)
    llvm_cxxfilt = resolve_tool('llvm-cxxfilt', a.llvm_bin)

    a.out.mkdir(parents=True, exist_ok=True)
    data = a.binary.read_bytes()
    ss, h = parse_sections(data)
    st = ss[h[13]]
    names = data[st[4]:st[4] + st[5]]
    fat = next((s for s in ss if names[s[0]:].split(b'\0')[0] == b'.hip_fatbin'), None)
    wrappers = next((s for s in ss if names[s[0]:].split(b'\0')[0] == b'.hipFatBinSegment'), None)
    if fat is None or wrappers is None:
        raise RuntimeError(f'missing .hip_fatbin or .hipFatBinSegment section in {a.binary}')
    wrapper_data = data[wrappers[4]:wrappers[4] + wrappers[5]]
    if len(wrapper_data) % 24 != 0:
        raise RuntimeError(f'unexpected .hipFatBinSegment size {len(wrapper_data)} in {a.binary}')
    wrapper_count = len(wrapper_data) // 24
    if not all(wrapper_data[i:i + 4] == b'FPIH' for i in range(0, len(wrapper_data), 24)):
        raise RuntimeError(f'unexpected .hipFatBinSegment magic in {a.binary}')
    blob = data[fat[4]:fat[4] + fat[5]]

    kernels, objects = [], []
    for match in re.finditer(b'\x7fELF', blob):
        off = match.start()
        d = blob[off:]
        if d[:6] != b'\x7fELF\x02\x01':
            continue
        es, eh = parse_sections(d)
        if eh[2] != 224 or d[7] != 64:
            continue
        size = max(
            eh[6] + eh[11] * eh[12],
            eh[5] + eh[9] * eh[10],
            eh[8],
            *(s[4] + s[5] for s in es if s[1] != 8),
        )
        code = a.out / f'amdhsa-{len(objects):03d}.elf'
        code.write_bytes(d[:size])
        notes = subprocess.check_output([llvm_readelf, '--notes', str(code)], text=True)
        met = re.search(r'(?ms)^[ \t]*---[ \t]*\n(.*?)^[ \t]*\.\.\.', notes)
        if not met:
            raise RuntimeError(f'no AMDHSA metadata: {code}')
        metadata = yaml.safe_load(met.group(1))
        objects.append({
            'file': code.name,
            'fatbin_offset': off,
            'size': size,
            'kernel_count': len(metadata['amdhsa.kernels']),
        })
        for k in metadata['amdhsa.kernels']:
            kernels.append({'object': code.name, **k})

    if not (len(objects) == blob.count(b'\x7fELF') == wrapper_count):
        raise RuntimeError(
            f'incomplete fatbin extraction: objects={len(objects)} elf_magics={blob.count(b"\\x7fELF")} wrappers={wrapper_count}'
        )
    raw_names = [k['.name'] for k in kernels]
    demangled = subprocess.check_output(
        [llvm_cxxfilt], input='\n'.join(raw_names) + '\n', text=True
    ).splitlines()

    all_spills, all_vgpr_over_128, hot = [], [], []
    for k, dem in zip(kernels, demangled):
        base = dem.replace('(anonymous namespace)', '{anonymous}').split('(', 1)[0].split('<', 1)[0].split('::')[-1].split()[-1]
        rec = {
            'object': k['object'],
            'name': k['.name'],
            'base': base,
            'demangled': dem,
            'vgpr': k.get('.vgpr_count', 0),
            'sgpr': k.get('.sgpr_count', 0),
            'private_bytes': k.get('.private_segment_fixed_size', 0),
            'vgpr_spills': k.get('.vgpr_spill_count', 0),
            'sgpr_spills': k.get('.sgpr_spill_count', 0),
            'lds_bytes': k.get('.group_segment_fixed_size', 0),
        }
        if rec['private_bytes'] != 0 or rec['vgpr_spills'] != 0 or rec['sgpr_spills'] != 0:
            all_spills.append(rec)
        if rec['vgpr'] > 128:
            all_vgpr_over_128.append(rec)
        if base in HOT_PREFIXES:
            hot.append(rec)

    hot_spills = [r for r in hot if r['private_bytes'] != 0 or r['vgpr_spills'] != 0 or r['sgpr_spills'] != 0]
    hot_over128 = [r for r in hot if r['vgpr'] > 128]
    missing = sorted(set(HOT_PREFIXES) - {r['base'] for r in hot})
    result = {
        'binary': str(a.binary.name),
        'sha256': hashlib.sha256(data).hexdigest(),
        'elf_objects': len(objects),
        'total_kernels': len(kernels),
        'hot_kernel_instances': len(hot),
        'missing': missing,
        'all_spill_count': len(all_spills),
        'hot_spill_count': len(hot_spills),
        'all_vgpr_over_128_count': len(all_vgpr_over_128),
        'hot_vgpr_over_128_count': len(hot_over128),
        'hot_spills': hot_spills,
        'hot_over128': hot_over128,
        'all_spills': all_spills[:100],
    }
    (a.out / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')

    md = [
        '# AMDHSA ELF Audit (gfx906)',
        f"- Binary: `{a.binary.name}` (sha256 `{result['sha256'][:16]}...`)",
        f"- ELFs: `{len(objects)}`, Total kernels: `{len(kernels)}`, Hot instances: `{len(hot)}`, Missing: `{missing}`",
        f"- All spills: `{len(all_spills)}`, Hot spills: `{len(hot_spills)}`",
        f"- All VGPR>128: `{len(all_vgpr_over_128)}`, Hot VGPR>128: `{len(hot_over128)}`",
        '',
        '## Hot Kernels (sorted by spills / VGPR desc)',
        '| Base | VGPR | SGPR | Priv B | VGPR spill | SGPR spill | LDS B | Demangled |',
        '|---|---:|---:|---:|---:|---:|---:|---|',
    ]
    for r in sorted(hot, key=lambda x: (-x['vgpr_spills'], -x['sgpr_spills'], -x['private_bytes'], -x['vgpr']))[:100]:
        md.append(
            f"| `{r['base']}` | {r['vgpr']} | {r['sgpr']} | {r['private_bytes']} | "
            f"{r['vgpr_spills']} | {r['sgpr_spills']} | {r['lds_bytes']} | `{r['demangled'][:120]}` |"
        )
    (a.out / 'hot-kernels.md').write_text('\n'.join(md) + '\n')

    print(json.dumps({
        k: result[k] for k in (
            'sha256', 'elf_objects', 'total_kernels', 'hot_kernel_instances', 'missing',
            'all_spill_count', 'hot_spill_count', 'all_vgpr_over_128_count', 'hot_vgpr_over_128_count',
        )
    }, indent=2))
    return 1 if (hot_spills or missing or (a.strict_all and all_spills)) else 0


if __name__ == '__main__':
    raise SystemExit(main())
