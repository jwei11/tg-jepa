# Inspect pickle opcodes WITHOUT executing anything (pickletools.genops does not run code).
import sys, pickletools, itertools
path = sys.argv[1]; n = int(sys.argv[2])
with open(path, 'rb') as f:
    for i, (op, arg, pos) in enumerate(itertools.islice(pickletools.genops(f), n)):
        a = arg
        if isinstance(a, (bytes, bytearray)):
            a = f'<bytes len={len(a)}>'
        print(pos, op.name, a)
