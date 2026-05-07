# GitHub Setup

This folder can be pushed as its own public GitHub repository. It should not be
placed inside the Overleaf manuscript submodule.

## Standalone Repository

From this artifact directory:

```bash
git init
git add .
git commit -m "Initial paper artifact"
git branch -M main
git remote add origin https://github.com/FranzJS/Practical-sublinear-time-sparse-recovery.git
git push -u origin main
```

## Record It From The Private Wiki

After the public repository exists, the outer private wiki can track it as a
submodule, analogous to the Overleaf manuscript repository:

```bash
git submodule add --force https://github.com/FranzJS/Practical-sublinear-time-sparse-recovery.git artifacts/practical-sublinear-time-sparse-recovery
git add .gitmodules artifacts/practical-sublinear-time-sparse-recovery
git commit -m "Add public paper artifact submodule"
```

If the folder has already been initialized and pushed before `git submodule add`
is run, Git should reuse the existing nested repository at that path. If Git
refuses because the path is already populated, move the folder aside, add the
submodule, copy the files back into the submodule checkout, commit inside the
submodule, and then commit the submodule pointer in the private wiki.
