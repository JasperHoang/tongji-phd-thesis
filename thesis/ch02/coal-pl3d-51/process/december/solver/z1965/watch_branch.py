"""Monitor a disjoint run lineage without assigning it as the selected trajectory."""
from make_branch import A
from pathlib import Path
import sys
import track_progress
target=(A/sys.argv[-1]).resolve();target.relative_to(A)
write=track_progress.atomic
def local(p,v):write(target/Path(p).name,v)
track_progress.atomic=local
track_progress.watch(sys.argv[1:])
