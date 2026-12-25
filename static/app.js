const $ = (id) => document.getElementById(id);

function chips(el, items, cls, emptyText) {
  el.innerHTML = "";
  if (!items.length) { el.textContent = emptyText; return; }
  items.forEach((item) => {
    const span = document.createElement("span");
    span.className = "chip " + cls;
    span.textContent = item;
    el.appendChild(span);
  });
}

$("sampleBtn").addEventListener("click", async () => {
  const data = await (await fetch("/api/sample")).json();
  $("resume").value = data.resume;
  $("job").value = data.job_description;
  $("status").textContent = "Sample loaded — now tap Analyze match.";
});

$("analyzeBtn").addEventListener("click", async () => {
  $("status").textContent = "Analyzing…";
  const form = new FormData();
  form.append("resume", $("resume").value);
  form.append("job_description", $("job").value);
  const file = $("resumeFile").files[0];
  if (file) form.append("resume_file", file);

  const response = await fetch("/api/analyze", { method: "POST", body: form });
  const data = await response.json();
  if (!response.ok) { $("status").textContent = data.error || "Something went wrong."; return; }

  $("status").textContent = "";
  $("result").classList.remove("hidden");
  $("score").textContent = data.final_score + "%";
  $("ring").style.setProperty("--p", data.final_score);
  $("verdict").textContent = data.verdict;
  $("breakdown").textContent =
    `Skill coverage: ${data.skill_coverage_percent ?? "n/a"}% · ` +
    `TF-IDF similarity: ${data.tfidf_similarity_percent}% (${data.engine})`;
  $("note").textContent = data.scoring_note;
  chips($("matched"), data.matched_skills, "good", "No taxonomy skills matched yet.");
  chips($("missing"), data.missing_skills, "bad", "No missing skills from the taxonomy. Nice.");
  chips($("keywords"),
    data.top_keywords.map(k => `${k.in_resume ? "✓" : "✗"} ${k.keyword}`), "", "No keywords found.");

  const list = $("recommendations");
  list.innerHTML = "";
  data.recommendations.forEach((text) => {
    const li = document.createElement("li");
    li.textContent = text;
    list.appendChild(li);
  });
  $("result").scrollIntoView({ behavior: "smooth" });
});
