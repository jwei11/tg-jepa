# Histogram of byte-blob lengths in a pickle, WITHOUT executing it (pickletools.genops only parses opcodes).
import sys, pickletools, collections
path = sys.argv[1]
c = collections.Counter(); globals_seen = collections.Counter(); strs = collections.Counter()
with open(path, 'rb') as f:
    for op, arg, pos in pickletools.genops(f):
        if isinstance(arg, (bytes, bytearray)):
            c[len(arg)] += 1
        elif op.name in ('SHORT_BINUNICODE', 'BINUNICODE') and len(strs) < 50:
            strs[arg] += 1
print('blob lengths (len: count), top 10:', c.most_common(10))
print('strings:', strs.most_common(20))
