/**
 * Temario y PDFs view: upload single files, ingest local BOE/user_docs folders,
 * poll live job progress, and inspect active vs superseded indexed legislation.
 */

import { api } from "../api.js";
import { badge, banner, clear, el, sourceTypeBadge } from "../dom.js";

export function createCorpusView(container, { onCorpusChanged }) {
  let pollTimer = null;

  const statusArea = el("div");
  const progressHost = el("div");
  const docsHost = el("div");

  // Upload form elements
  const fileInput = el("input", {
    id: "corpus-file-input",
    type: "file",
    accept: ".pdf,.txt,.md,.markdown",
    required: true,
  });
  const sourceTypeSelect = el("select", { id: "corpus-source-select" }, [
    el("option", { value: "boe_official", text: "Normativa Oficial BOE / DOUE" }),
    el("option", { value: "syllabus_scope", text: "Alcance de bloque (alcance.txt)" }),
    el("option", { value: "private_notes", text: "Apuntes privados (local, no Git)" }),
  ]);
  const uploadBlockInput = el("input", {
    id: "corpus-block-input",
    type: "text",
    placeholder: "Ej. B3",
  });
  const uploadLawInput = el("input", {
    id: "corpus-law-input",
    type: "text",
    placeholder: "Ej. BOE-A-2015-10565",
  });
  const uploadBtn = el("button", {
    type: "submit",
    className: "btn btn-primary",
    text: "Subir e ingestar archivo",
  });

  // Filter elements for document table
  const filterSourceSelect = el("select", { id: "filter-source-select" }, [
    el("option", { value: "", text: "Todos los orígenes" }),
    el("option", { value: "boe_official", text: "BOE Oficial" }),
    el("option", { value: "syllabus_scope", text: "Alcance" }),
    el("option", { value: "private_notes", text: "Apuntes Privados" }),
  ]);
  const filterHistCheck = el("input", { id: "filter-hist-check", type: "checkbox" });

  filterSourceSelect.addEventListener("change", () => refresh());
  filterHistCheck.addEventListener("change", () => refresh());

  function stopPolling() {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  function renderJobProgress(job) {
    clear(progressHost);
    if (!job) return;
    const doneFiles = job.processed_files + job.skipped_files + job.failed_files;
    const pct = job.total_files > 0 ? Math.round((doneFiles / job.total_files) * 100) : 0;
    const isTerminal = ["completed", "completed_with_errors", "failed"].includes(job.status);

    const statusVariant =
      job.status === "completed"
        ? "ok"
        : job.status === "failed"
          ? "err"
          : job.status === "completed_with_errors"
            ? "warn"
            : "brand";

    const fill = el("div", {
      className: `bar-fill ${statusVariant === "ok" ? "is-ok" : statusVariant === "err" ? "is-err" : ""}`,
    });
    fill.style.inlineSize = `${isTerminal ? 100 : Math.max(6, pct)}%`;

    const nodes = [
      el("div", { className: "row-between" }, [
        el("strong", { text: `Trabajo de ingesta: ${job.target_path}` }),
        badge(job.status, statusVariant),
      ]),
      el("div", { className: "bar-track" }, [fill]),
      el("div", { className: "row muted" }, [
        el("span", {
          text: `Archivos: ${doneFiles}/${job.total_files} (nuevos: ${job.processed_files}, sin cambios SHA-256: ${job.skipped_files}, fallos: ${job.failed_files})`,
        }),
        el("span", {
          text: `Páginas: ${job.total_pages} · Chunks: ${job.total_chunks} · Lotes embeddings: ${job.embedded_batches}`,
        }),
      ]),
    ];

    if (job.current_file) {
      nodes.push(el("div", { className: "muted", text: `Procesando ahora: ${job.current_file}` }));
    }
    if (job.errors && job.errors.length > 0) {
      nodes.push(
        el(
          "ul",
          { className: "option-rationale-list" },
          job.errors.map((e) => el("li", { text: `${e.file}: ${e.error}` })),
        ),
      );
    }

    progressHost.appendChild(el("div", { className: "card stack" }, nodes));
  }

  function startPolling(jobId) {
    stopPolling();
    const pollOnce = async () => {
      try {
        const job = await api.getJob(jobId);
        renderJobProgress(job);
        if (["completed", "completed_with_errors", "failed"].includes(job.status)) {
          stopPolling();
          await refresh();
          onCorpusChanged();
        }
      } catch (err) {
        stopPolling();
        statusArea.appendChild(banner(`Error consultando trabajo: ${err.message}`, "err"));
      }
    };
    pollOnce();
    pollTimer = setInterval(pollOnce, 1500);
  }

  async function triggerLocalFolder(target, label) {
    clear(statusArea);
    try {
      const accepted = await api.ingestLocalPath({ target });
      statusArea.appendChild(
        banner(`Ingesta iniciada en segundo plano para ${label} (Job ${accepted.job_id.slice(0, 8)}).`, "ok"),
      );
      startPolling(accepted.job_id);
    } catch (err) {
      statusArea.appendChild(banner(`No se pudo iniciar ingesta de ${label}: ${err.message}`, "err"));
    }
  }

  async function handleUpload(evt) {
    evt.preventDefault();
    const file = fileInput.files && fileInput.files[0];
    if (!file) return;
    uploadBtn.disabled = true;
    uploadBtn.textContent = "Subiendo…";
    clear(statusArea);
    try {
      const form = new FormData();
      form.append("file", file);
      form.append("source_type", sourceTypeSelect.value);
      if (uploadBlockInput.value.trim()) form.append("block", uploadBlockInput.value.trim());
      if (uploadLawInput.value.trim()) form.append("law_code", uploadLawInput.value.trim());
      const accepted = await api.ingestUpload(form);
      fileInput.value = "";
      statusArea.appendChild(
        banner(`Archivo recibido (${accepted.target_path}). Indexando en segundo plano…`, "ok"),
      );
      startPolling(accepted.job_id);
    } catch (err) {
      statusArea.appendChild(banner(`Error al subir archivo: ${err.message}`, "err"));
    } finally {
      uploadBtn.disabled = false;
      uploadBtn.textContent = "Subir e ingestar archivo";
    }
  }

  async function refresh() {
    try {
      const [docs, jobs] = await Promise.all([
        api.listDocuments({
          sourceType: filterSourceSelect.value || null,
          includeHistorical: filterHistCheck.checked,
        }),
        api.listJobs(5),
      ]);
      if (!pollTimer && jobs && jobs.length > 0 && jobs[0].status === "running") {
        startPolling(jobs[0].id);
      } else if (!pollTimer && jobs && jobs.length > 0) {
        renderJobProgress(jobs[0]);
      }
      renderDocumentsTable(docs);
    } catch (err) {
      statusArea.appendChild(banner(`Error cargando temario: ${err.message}`, "err"));
    }
  }

  function renderDocumentsTable(docs) {
    clear(docsHost);
    if (!docs || docs.length === 0) {
      docsHost.appendChild(
        banner(
          "No hay documentos indexados con este filtro. Usa los botones superiores para ingestar " +
            "tus PDFs locales de `data/boe_pdfs/` o sube un PDF/TXT.",
        ),
      );
      return;
    }

    const rows = docs.map((d) => {
      const shortBlocks = (d.blocks || []).filter((b) => /^B\d+$/.test(b));
      return el("tr", {}, [
        el("td", { "data-label": "Código", text: d.law_code }),
        el("td", { "data-label": "Título", text: d.title }),
        el("td", { "data-label": "Origen" }, [sourceTypeBadge(d.source_type)]),
        el("td", { "data-label": "Bloques" }, [
          el(
            "div",
            { className: "row" },
            shortBlocks.length ? shortBlocks.map((b) => badge(b, "")) : [badge("Sin bloque", "")],
          ),
        ]),
        el("td", { "data-label": "Págs.", text: String(d.page_count) }),
        el("td", { "data-label": "Vigencia" }, [
          d.vigente ? badge("Vigente", "ok") : badge("Sustituida", "warn"),
        ]),
      ]);
    });

    const table = el("table", { className: "data-table" }, [
      el("thead", {}, [
        el("tr", {}, [
          el("th", { text: "Código" }),
          el("th", { text: "Título" }),
          el("th", { text: "Origen" }),
          el("th", { text: "Bloques" }),
          el("th", { text: "Págs." }),
          el("th", { text: "Vigencia" }),
        ]),
      ]),
      el("tbody", {}, rows),
    ]);

    docsHost.appendChild(
      el(
        "div",
        {
          className: "table-wrapper",
          tabindex: "0",
          role: "region",
          "aria-label": "Documentos normativos indexados",
        },
        [table],
      ),
    );
  }

  const folderCard = el("div", { className: "card stack" }, [
    el("h2", { className: "section-title", text: "Ingesta de carpetas locales (idempotente por SHA-256)" }),
    el("p", {
      className: "muted",
      text:
        "Los PDFs oficiales del BOE en `data/boe_pdfs/` y tus apuntes privados en `user_docs/` " +
        "permanecen excluidos de Git. Si re-ingestas, los archivos sin cambios se saltan en 0 lotes.",
    }),
    el("div", { className: "row" }, [
      el("button", {
        type: "button",
        className: "btn btn-primary",
        text: "Ingestar data/boe_pdfs/",
        onClick: () => triggerLocalFolder("boe_pdfs", "data/boe_pdfs/"),
      }),
      el("button", {
        type: "button",
        className: "btn",
        text: "Ingestar user_docs/ (Privado)",
        onClick: () => triggerLocalFolder("user_docs", "user_docs/"),
      }),
      el("button", {
        type: "button",
        className: "btn",
        text: "Ingestar muestra sample_docs/",
        onClick: () => triggerLocalFolder("sample_docs", "sample_docs/"),
      }),
    ]),
  ]);

  const uploadForm = el("form", { className: "card stack", onSubmit: handleUpload }, [
    el("h3", { className: "section-title", text: "Subir un PDF / TXT / MD individual (máx. 50 MB)" }),
    el("div", { className: "row" }, [
      el("div", { className: "field", style: "flex: 1.3" }, [
        el("label", { for: "corpus-file-input", text: "Archivo (.pdf, .txt, .md)" }),
        fileInput,
      ]),
      el("div", { className: "field", style: "flex: 1" }, [
        el("label", { for: "corpus-source-select", text: "Clasificación" }),
        sourceTypeSelect,
      ]),
      el("div", { className: "field" }, [
        el("label", { for: "corpus-block-input", text: "Bloque (opcional)" }),
        uploadBlockInput,
      ]),
      el("div", { className: "field" }, [
        el("label", { for: "corpus-law-input", text: "Código de ley (reforma)" }),
        uploadLawInput,
      ]),
    ]),
    el("div", { className: "row-between" }, [
      el("span", {
        className: "muted",
        text: "Si subes una nueva versión con el mismo código de ley, la anterior pasa a Sustituida (vigente=false).",
      }),
      uploadBtn,
    ]),
  ]);

  const docsCard = el("div", { className: "card stack" }, [
    el("div", { className: "row-between" }, [
      el("h3", { className: "section-title", text: "Normativa y documentos indexados" }),
      el("div", { className: "row" }, [
        filterSourceSelect,
        el("label", { className: "row muted" }, [filterHistCheck, "Mostrar versiones sustituidas"]),
      ]),
    ]),
    docsHost,
  ]);

  clear(container);
  container.appendChild(
    el("div", { className: "stack" }, [folderCard, uploadForm, statusArea, progressHost, docsCard]),
  );

  return { refresh };
}
