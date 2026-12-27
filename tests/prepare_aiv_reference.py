#!/usr/bin/env python3
"""Prepare isolated scalar references for two kernels with unstable stock output.

Run on the original OminiX-Ascend tree. Only synchronization changes, not
arithmetic. Compile the resulting sources in a separate output directory.
"""
import argparse
from pathlib import Path
import shutil


def insert_barrier(source, kernel, before):
    start = source.index('void ' + kernel + '(')
    end = source.index('\n}', start)
    offset = source.index(before, start, end)
    indent = before[:len(before) - len(before.lstrip())]
    return source[:offset] + indent + 'PipeBarrier<PIPE_ALL>();\n' + source[offset:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    # Use a new directory. Neither the baseline nor any prior results are modified.
    args.output.mkdir(parents=True, exist_ok=False)
    q = Path('qwen_common/ascend_kernels')
    (args.output / q).mkdir(parents=True)
    shutil.copy2(args.source / q / 'compile_kernels.sh', args.output / q)
    q /= 'qwen_aiv_kernels.cpp'
    # MTE2 must wait for the previous tile's K/V casts to finish.
    speech = insert_barrier((args.source / q).read_text(), 'qwen_fused_flash_decode_gqa_f16',
                            '            for (int32_t j = 0; j < cnt; ++j) {')
    (args.output / q).write_text(speech)
    m = Path('mistral5-ascend/kernels/mistral5_aiv_kernels.cpp')
    (args.output / m.parent).mkdir(parents=True)
    # Each head reuses the same BF16 buffer. A fully valid tile also needs
    # the vector-to-MTE3 barrier that partial tiles get during masking.
    op = 'm5_dsa_indexer_reduce_f32'
    mistral = insert_barrier((args.source / m).read_text(), op,
                             '                DataCopyPad(bf, g_dots[off], cp_in, pad_bf);')
    mistral = insert_barrier(mistral, op, '        DataCopyExtParams cp_out{')
    (args.output / m).write_text(mistral)


if __name__ == '__main__':
    main()
