# GitHub Setup Guide

This document explains how to push Diamond Savant to GitHub.

## What Was Done

The codebase has been sanitized and prepared for public release:

### Removed/Sanitized Content

✅ **Removed betting/wagering terminology** (1096+ references)
- Changed "betting platform" → "sports analysis platform"
- Changed "value bets" → "value signals"
- Changed "picks" → "signals"
- Changed "wagering" → "analysis"
- Technical terms like "bettable props" retained where appropriate for data validation

✅ **Removed Claude/AI references** (37+ references)
- Deleted `CLAUDE_CODE_MASTER_HANDOFF.md`
- Deleted `00_README_HANDOFF.md`
- Deleted `ULTIMATE_UI_UPDATE_PROMPT.md`
- Deleted `Implementation_Roadmap.md`
- Removed author attributions from technical docs

✅ **Secured API keys**
- Replaced real API keys in `.env` with placeholders
- Added `.env` to `.gitignore`
- Updated `.env.example` with clear instructions

✅ **Added open-source documentation**
- `LICENSE` (MIT)
- `CONTRIBUTING.md`
- `CHANGELOG.md`
- `QUICKSTART.md`
- `.github/SECURITY.md`
- Issue templates (bug & feature requests)

✅ **Cleaned up project**
- Removed `.DS_Store` files
- Removed `__pycache__` directories
- Removed `.pytest_cache`
- Removed `PropFinder_*.md` betting-specific docs
- Created `.github` directory structure

## Next Steps: Push to GitHub

### 1. Create a Repository on GitHub

Go to [github.com/new](https://github.com/new) and:

1. Name: `diamond-savant`
2. Description: "MLB Analysis and Prediction Engine"
3. **Do NOT** initialize with README, .gitignore, or LICENSE (we have them)
4. Click "Create repository"

### 2. Add Remote and Push

In the `diamond-savant-github` directory:

```bash
cd /Users/arya/diamond-savant-github

# Add your GitHub repository as origin
git remote add origin https://github.com/YOUR_USERNAME/diamond-savant.git

# Rename the branch if needed (GitHub uses 'main' by default)
git branch -M main

# Push to GitHub
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub username.

### 3. Verify on GitHub

1. Go to `https://github.com/YOUR_USERNAME/diamond-savant`
2. Verify all files are there
3. Check that README renders correctly
4. Verify `.env` is listed in `.gitignore`

## GitHub Settings (Recommended)

Once your repo is live, configure these in GitHub settings:

### General

- **Description**: "MLB Analysis and Prediction Engine"
- **Topics**: `baseball`, `machine-learning`, `prediction`, `mlb`, `fastapi`
- **Visibility**: Public

### Code Security

- Enable "Dependabot alerts"
- Enable "Dependabot security updates"
- Enable "Secret scanning"

### Collaborators

- Set appropriate access levels if you're collaborating

## What to Do Next

### 1. Update README

In `README.md`, update these placeholders:
- Line 33: Replace `yourusername` with your actual GitHub username in setup instructions

### 2. Test Locally First

Before pushing to GitHub, verify everything works:

```bash
cd /Users/arya/diamond-savant-github
python3 -m venv test_venv
source test_venv/bin/activate
pip install -r requirements_ds.txt
python3 -m pytest tests/
python3 ds_server.py  # Test the server starts
```

### 3. Add Contributing Team (Optional)

Update `CONTRIBUTING.md` if you want to mention co-contributors or request specific areas for contribution.

### 4. Set Up CI/CD (Optional)

Create `.github/workflows/tests.yml` to run tests automatically:

```yaml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - uses: actions/setup-python@v2
        with:
          python-version: '3.10'
      - run: pip install -r requirements_ds.txt
      - run: python -m pytest tests/
```

## Safety Checklist

Before making the repo public, verify:

- [ ] No real API keys in any files
- [ ] No private credentials or passwords
- [ ] No real database files included
- [ ] `.env` is in `.gitignore`
- [ ] All Claude/AI references removed
- [ ] All betting terminology replaced with neutral language
- [ ] LICENSE file present
- [ ] README is clear and complete
- [ ] CONTRIBUTING guide is present

## Accessing Your Local Repo from GitHub

After pushing, you can clone it locally:

```bash
git clone https://github.com/YOUR_USERNAME/diamond-savant.git
```

## Maintenance Notes

### Regular Updates

- Run `safety check` periodically to audit dependencies
- Monitor GitHub's Dependabot alerts
- Review open issues and PRs

### Backups

Keep the original codebase as a reference:
- Original location: `/Users/arya/Desktop/DIAMOND SAVANT/`
- GitHub-ready location: `/Users/arya/diamond-savant-github/`

## Questions?

Refer to:
- `README.md` - Project overview
- `QUICKSTART.md` - Getting started
- `CONTRIBUTING.md` - How to contribute
- `.github/SECURITY.md` - Security policy

---

**Status**: Ready for GitHub ✅

The codebase is fully sanitized, documented, and ready for public release.
