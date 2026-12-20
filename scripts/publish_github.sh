#!/usr/bin/env bash
# Publish this folder as a public GitHub repository and turn on GitHub Pages.
#
#   ./scripts/publish_github.sh <your-github-username>
#
# Needs the GitHub CLI, signed in once:  brew install gh && gh auth login
set -euo pipefail

USER_NAME="${1:?usage: ./scripts/publish_github.sh <github-username>}"
REPO="tracepath"
cd "$(dirname "$0")/.."

command -v gh >/dev/null || { echo "Install the GitHub CLI first: brew install gh"; exit 1; }
gh auth status >/dev/null 2>&1 || { echo "Sign in first: gh auth login"; exit 1; }

# Fill in the links to the repository and the live page.
perl -pi -e "s#LIVE_URL#https://${USER_NAME}.github.io/${REPO}/#g" README.md
perl -pi -e "s#REPO_URL#https://github.com/${USER_NAME}/${REPO}#g" index.html

if [ ! -d .git ]; then
  git init -q -b main
fi
git add -A
git commit -q -m "Tracepath: GraphRAG assistant for on-call engineers" || true

gh repo create "${USER_NAME}/${REPO}" --public --source . --remote origin --push \
  --description "Conversational GraphRAG assistant for on-call engineers: hybrid search, Redis Streams microservices, open-source LLM"

# Serve the repository root (index.html) with GitHub Pages.
gh api -X POST "repos/${USER_NAME}/${REPO}/pages" -f "source[branch]=main" -f "source[path]=/" >/dev/null \
  || echo "Pages may already be on. Check Settings > Pages in the repository."

echo
echo "Code:      https://github.com/${USER_NAME}/${REPO}"
echo "Live demo: https://${USER_NAME}.github.io/${REPO}/  (the first build takes a minute or two)"
