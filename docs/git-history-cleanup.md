# Git History Privacy Cleanup

The v1 repository committed the following biometric/privacy-sensitive paths in its history:

- `models/` (`face_model.pkl` raw flattened face vectors, `label_encoder.pkl` user names)
- `data/screenshots/` (12 screenshots depicting faces and user flows)
- `src/data/raw/` (historical raw face photos)
- `src/data/row/` (historical raw face photos)
- `src/dataset/` (historical user face photos)
- `src/PY/face-auth-system/src/data/row/` (nested historical raw face photos)

`models/` and `data/screenshots/` have already been **untracked** from the Git index and added to `.gitignore`, so future commits will not include them. However, all six paths still exist in earlier commits on GitHub until history is force-pushed.

## Recommended: purge with `git-filter-repo`

1. Make a fresh backup clone first:
   ```powershell
   git clone --mirror https://github.com/Dagim-Tadesse/face-auth-system.git face-auth-backup.git
   ```
2. Install `git-filter-repo`:
   ```powershell
   pip install git-filter-repo
   ```
3. Run in a **fresh clone** (recommended by `git-filter-repo`):
   ```powershell
   git clone --no-local face-auth-backup.git face-auth-clean
   cd face-auth-clean
   git filter-repo --force --invert-paths `
     --path models/ `
     --path data/screenshots/ `
     --path src/data/raw/ `
     --path src/data/row/ `
     --path src/dataset/ `
     --path src/PY/face-auth-system/src/data/row/
   ```
4. Verify no sensitive files remain in history:
   ```powershell
   git log --all --name-only --pretty=format: | Sort-Object -Unique | Where-Object { $_ -match '\.(jpg|jpeg|png|webp|pkl|joblib|onnx|db|sqlite)$' }
   ```
5. Force-push cleaned history (coordinate with collaborators; anyone else must re-clone):
   ```powershell
   git remote add origin https://github.com/Dagim-Tadesse/face-auth-system.git
   git push --force --all
   git push --force --tags
   ```
6. Note: if the repository was public, treat any previously pushed biometric artifacts or names as already exposed. Rotate any secrets if applicable and optionally contact GitHub Support to clear cached PR commits if needed.
