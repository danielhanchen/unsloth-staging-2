"""Record a project working folder with one Studio tree, check it with another (#20788)."""

import argparse
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--backend", required = True)
ap.add_argument("--home", required = True)
ap.add_argument("--folder", required = True)
ap.add_argument("--phase", choices = ("record", "check"), required = True)
ap.add_argument("--label", required = True)
a = ap.parse_args()

sys.path.insert(0, a.backend)
os.environ["UNSLOTH_STUDIO_HOME"] = os.path.join(a.home, "studio")
projects = os.path.join(a.home, "projects")
os.makedirs(projects, exist_ok = True)
os.environ["UNSLOTH_STUDIO_PROJECTS_HOME"] = projects
from storage import studio_db

assert os.path.realpath(studio_db.__file__).startswith(os.path.realpath(a.backend)), studio_db.__file__
if a.phase == "record":
    st = os.stat(a.folder)
    studio_db.upsert_chat_project(
        {"id": "p1", "name": "Repo", "createdAt": 1, "updatedAt": 1},
        working_folder = (a.folder, (st.st_dev, st.st_ino)),
    )
project = studio_db.get_chat_project("p1")
st = os.stat(a.folder)
print("SIM " + json.dumps({
    "label": a.label,
    "phase": a.phase,
    "dev:ino now": f"{st.st_dev}:{st.st_ino}",
    "saved": project.get("workingFolderIdentity"),
    "stable": project.get("workingFolderStableIdentity"),
    "status": studio_db.project_working_folder_status(project),
    "usable": studio_db.available_project_working_folder(project) is not None,
}))
