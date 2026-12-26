"""Ask the kernel to drop clean file pages of the candidate trees before the memory gate.

POSIX_FADV_DONTNEED is advisory and deletes no data; the memory gate still decides.
Stdlib only: runs as `python3 release_cache.py DIR...` or `python3 - DIR... < release_cache.py`.
"""
import json
import os
import sys


def release(roots):
    advise = getattr(os, "posix_fadvise", None)  # Linux only; the Mac tests still walk the tree
    files = advised = 0
    for root in roots:
        for folder, _, names in os.walk(root):
            for name in names:
                path = os.path.join(folder, name)
                if os.path.islink(path) or not os.path.isfile(path):
                    continue
                try:
                    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
                except OSError:
                    continue  # vanished or unreadable: nothing to release
                try:
                    if advise:
                        os.fsync(fd)  # DONTNEED skips dirty pages; a fresh download may still have some
                        advise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    advised += os.fstat(fd).st_size
                    files += 1
                finally:
                    os.close(fd)
    return {"files": files, "bytes_advised": advised, "fadvise": advise is not None, "data_deleted": False}


if __name__ == "__main__":
    print(json.dumps(release(sys.argv[1:])))
