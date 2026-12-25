# CATI / MISA: Project Page

Static academic project website for **"Improving Audio Grounding in Referring Audio-Visual Segmentation via Counterfactual Audio-Text Intervention"** (*Transactions on Machine Learning Research, 12/2026*).

## Layout

| Path | Contents |
| :-- | :-- |
| `index.html` | Single-page project site with SEO, Open Graph, Twitter Card, Google Scholar (`citation_*`), Dublin Core, and Schema.org JSON-LD metadata |
| `assets/styles.css` | Responsive stylesheet (zero external CDN dependencies) |
| `assets/main.js` | Tabs, diagnostic bar charts, figure lightbox, BibTeX copy |
| `assets/figures/` | High-resolution figures extracted from the TMLR manuscript |
| `llms.txt` | Concise `llms.txt`-formatted summary for AI agents and LLM search engines |
| `llms-full.txt` | Full plain-Markdown mirror of the paper, tables, limitations, and BibTeX for AI agents |
| `citation.bib` | Machine-readable BibTeX file (`chiew2026improving`) |
| `robots.txt` | Search engine and AI crawler allow rules with sitemap reference |
| `sitemap.xml` | XML sitemap with Google Image Sitemap entries for all paper figures |
| `.nojekyll` | Disables Jekyll preprocessing on GitHub Pages |
| `serve.py` | Local preview server (`http://127.0.0.1:8000/`) |

## Automatic Deployment via GitHub Actions

[`.github/workflows/deploy-pages.yml`](../.github/workflows/deploy-pages.yml) deploys `page/` automatically to GitHub Pages whenever commits modifying `page/**` or the workflow are pushed to `main` (and can also be triggered manually via **Actions → Deploy Project Page to GitHub Pages → Run workflow**).

### One-time repository setup on GitHub

1. Open your repository on GitHub → **Settings** → **Pages**.
2. Under **Build and deployment → Source**, select **GitHub Actions**.
3. Push your commit to `main`; the site will be published at:
   `https://<your-github-username>.github.io/CATI/` (for this repo: `https://kyoyachuan.github.io/CATI/`).

## Previewing Locally or on a Remote Server

**Local preview** (binds to `127.0.0.1` by default):

```bash
cd page
python3 serve.py --port 8000
```

Then open `http://127.0.0.1:8000/` in your browser.

**Remote preview:** pass `--host` with your server's IP/interface (or keep `127.0.0.1` and forward the port over SSH):

```bash
# Direct bind to a remote interface
python3 serve.py --host <your-server-ip> --port 8000

# Or safer over SSH port forwarding (keeps server bound to 127.0.0.1):
#   remote: python3 serve.py --port 8000
#   local:  ssh -L 8000:127.0.0.1:8000 <user>@<remote-host>
```
