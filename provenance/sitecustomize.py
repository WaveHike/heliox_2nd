# This file is archived at the snapshot root by the launcher.
import os

if os.environ.get("PROVENANCE_EXECUTION"):
    try:
        from provenance.observe import start

        start()
    except BaseException:
        os._exit(121)
