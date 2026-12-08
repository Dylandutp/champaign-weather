"""Publish a reviewed checkout and its frozen artifacts to the authorized GitHub repository."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def run(args, cwd=ROOT, check=True):
    proc = subprocess.run([str(arg) for arg in args], cwd=cwd, check=False,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    if check and proc.returncode:
        raise RuntimeError(f"{Path(args[0]).name} {args[1]} failed:\n{proc.stdout}")
    return proc


def missing(reply):
    return reply.returncode and ("HTTP 404" in reply.stdout or "Not Found" in reply.stdout)


def deploy(repo, gh):
    owner, name = repo.split("/")
    if not owner or not name or name in (".", ".."):
        raise ValueError("Specify an owner/repository slug.")
    pin = json.loads((ROOT / ".github/model.json").read_text(encoding="utf-8"))
    bundle = ROOT / "output/models/bundle.joblib"
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != pin["sha256"]:
        raise ValueError("The local trained model does not match the pinned release.")
    if run(["git", "status", "--porcelain"]).stdout.strip():
        raise RuntimeError("Commit the reviewed project changes before publishing.")
    def api(*args, check=True):
        return run([gh, "api", *args], check=check)
    if api("user", "--jq", ".login").stdout.strip().lower() != owner.lower():
        raise RuntimeError("The GitHub CLI account must match the repository owner.")
    exists = api(f"repos/{repo}", check=False)
    if missing(exists):
        run([gh, "repo", "create", repo, "--public", "--description", "Champaign next-day temperature and weather from Willard Airport observations"])
    elif exists.returncode:
        raise RuntimeError(exists.stdout)
    url = f"https://github.com/{repo}.git"
    # gh handles its own credentials. Never put credentials into the remote URL.
    git = ["git", "-c", "credential.https://github.com.helper=",
           "-c", f'credential.https://github.com.helper=!"{Path(gh).as_posix()}" auth git-credential']
    remote = run(["git", "remote", "get-url", "origin"], check=False)
    if remote.returncode:
        run(["git", "remote", "add", "origin", url])
    elif remote.stdout.strip().removesuffix(".git").lower() != url.removesuffix(".git").lower():
        raise RuntimeError("The current origin differs from the requested repository.")
    run([*git, "push", "-u", "origin", "HEAD:main"])
    if not run([*git, "ls-remote", "--heads", "origin", "weather-data"]).stdout.strip():
        with tempfile.TemporaryDirectory() as temporary:
            state = Path(temporary)
            shutil.copytree(ROOT / "output/predictions/web", state / "web")
            shutil.copytree(ROOT / "output/figures", state / "figures")
            run(["git", "init", "-b", "weather-data"], state)
            run(["git", "add", "web", "figures"], state)
            run(["git", "-c", "user.name=Champaign Weather",
                 "-c", "user.email=weather@users.noreply.github.com",
                 "commit", "-m", "Seed verified calendar history and test figures"], state)
            run([*git, "push", url, "HEAD:weather-data"], state)
    tag = pin["tag"]
    release = api(f"repos/{repo}/releases/tags/{tag}", check=False)
    if missing(release):
        with tempfile.TemporaryDirectory() as temp:
            evaluation = Path(temp) / "evaluation.zip"
            with zipfile.ZipFile(evaluation, "w", zipfile.ZIP_DEFLATED) as archive:
                paths = [*(ROOT / "output/metrics").glob("*"), *(ROOT / "output/figures").glob("*.png"),
                         ROOT / "output/predictions/test_predictions.csv",
                         ROOT / "input/processed/features.csv", ROOT / "input/processed/actuals.csv",
                         ROOT / "input/processed/quality.csv", ROOT / "input/processed/nws_daily.csv"]
                for source in paths:
                    archive.write(source, source.relative_to(ROOT))
            run([gh, "release", "create", tag, bundle, bundle.with_name("metadata.json"), evaluation,
                 "--repo", repo, "--target", run(["git", "rev-parse", "HEAD"]).stdout.strip(),
                 "--title", tag, "--notes", "Frozen CMI models, rolling validation, held-out results and figures."])
    elif release.returncode:
        raise RuntimeError(release.stdout)
    else:
        found = next((a for a in json.loads(release.stdout)["assets"] if a["name"] == "bundle.joblib"), {})
        if found.get("digest") != f"sha256:{pin['sha256']}":
            raise ValueError("Existing release asset differs from the frozen model.")
    pages = api(f"repos/{repo}/pages", check=False)
    if missing(pages):
        api("-X", "POST", f"repos/{repo}/pages", "-f", "build_type=workflow")
    elif pages.returncode:
        raise RuntimeError(pages.stdout)
    elif json.loads(pages.stdout)["build_type"] != "workflow":
        api("-X", "PUT", f"repos/{repo}/pages", "-f", "build_type=workflow")
    run([gh, "workflow", "run", "pages.yml", "--repo", repo, "--ref", "main"])
    print(f"Publication dispatched. Inspect the Pages workflow in https://github.com/{repo}/actions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--gh", default=os.environ.get("GH_CLI") or shutil.which("gh"))
    args = parser.parse_args()
    if not args.gh:
        parser.error("Set --gh to the authenticated GitHub CLI executable.")
    deploy(args.repo, str(Path(args.gh).resolve()))
