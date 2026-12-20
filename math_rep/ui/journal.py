"""
Research-journal mode: stitch chosen history entries into one running Markdown document.
"""
import streamlit as st
from math_rep.modules.research_journal import build_journal_entry, generate_journal_markdown
from math_rep.modules import exporter, history
from math_rep.ui import history_panel
from math_rep.ui.actions import flash


def _solution_markdown(entry_id: int) -> str | None:
    """The whole saved solution as Markdown (problem, variables, equations, step-by-step working, results, checks): the same report the Share dialog exports.
    None when the entry is gone."""
    loaded = history.load(entry_id)
    if loaded is None:
        return None
    text, model, report, steps, scenarios = loaded
    try:
        return exporter.build_markdown(text, model, report, steps, scenarios)
    except Exception:  # noqa: BLE001  -- an old or odd entry still reads, just with the journal's shorter layout
        return generate_journal_markdown([build_journal_entry(entry_id, loaded)], title=f"Problem {entry_id}")


def _open_entry(entry_id: int) -> None:
    """on_click callback: a callback is followed by a rerun on its own, so this page never calls st.rerun() next to a toast (tests/test_toast_rerun.py)."""
    if not history_panel.open_in_solver(entry_id):
        flash("That problem is no longer in the history.", "⚠️")


def _reader_body(entry_id: int) -> None:
    md = _solution_markdown(entry_id)
    if md is None:
        st.warning("That problem is no longer in the history.")
        return
    # the buttons come first: the solution below can be long, and they should not need a scroll to reach
    left, right = st.columns(2)
    left.download_button("⬇️ Download (Markdown)", data=md, file_name=f"problem_{entry_id}.md", mime="text/markdown", key=f"journal_read_dl_{entry_id}", width="stretch")
    if right.button("Open in the solver", key=f"journal_read_open_{entry_id}", type="primary", icon=":material/restart_alt:", width="stretch",
                    help="Load it into the word-problem solver, like the History list does"):
        if history_panel.open_in_solver(entry_id):
            st.rerun()                          # a full rerun (a dialog reruns alone otherwise): closes the dialog and applies the mode switch
    st.markdown(md)


def _show_solution(entry_id: int, title: str) -> None:
    """The saved solution in a dialog, so reading it neither loses the place in the concept list nor replaces the problem open in the solver."""
    st.dialog(title, width="large")(lambda: _reader_body(entry_id))()


def render_research_journal_tab():
    """Concept-based browsing across solved-problem history, plus
    stitching a chosen set of entries into one combined Markdown
    document -- see concept_index.py and research_journal.py. This is
    the research-MEMORY layer: "what has this history actually
    covered" and "give me one document covering these problems,"
    neither of which the sidebar's one-at-a-time recent-history list
    supports on its own."""
    st.subheader("📔 Research journal")
    tab_browse, tab_build = st.tabs(["Browse by concept", "Build a journal"])

    with tab_browse:
        st.caption("Every concept (named formula, or domain when nothing more specific was "
                    "recognized) that's shown up across solved problems in history, most-common "
                    "first -- a map of what this history has actually covered.")
        concepts = history.list_concepts()
        if not concepts:
            st.caption("No concept-tagged problems yet -- solve and verify a problem first.")
        else:
            search = st.text_input("🔎 Filter concepts", key="concept_search",
                                     placeholder="e.g. energy, Newton, domain: mechanics")
            filtered = [c for c in concepts if search.strip().lower() in c["concept"].lower()] \
                if search.strip() else concepts
            if search.strip() and not filtered:
                st.caption(f"No concepts match \"{search}\".")
            for c in filtered:
                with st.expander(f"{c['concept']} ({c['count']})"):
                    matches = history.problems_for_concept(c["concept"])
                    for m in matches:
                        badge = "✅" if m["passed"] else "⚠️"
                        snippet = m["problem_text"][:90] + ("..." if len(m["problem_text"]) > 90 else "")
                        text_col, read_col, open_col = st.columns([8, 1.3, 1.3], vertical_alignment="center")
                        text_col.caption(f"{badge} [{m['id']}] {snippet}")
                        # an entry can be listed under several concepts, so the concept is part of the key
                        if read_col.button("Read", icon=":material/article:", key=f"journal_read_{c['concept']}_{m['id']}", type="tertiary",
                                           help="Read the solution that was saved"):
                            _show_solution(m["id"], f"[{m['id']}] {m['problem_text'][:60].rstrip()}" + ("…" if len(m["problem_text"]) > 60 else ""))
                        open_col.button("Open", icon=":material/restart_alt:", key=f"journal_open_{c['concept']}_{m['id']}", type="tertiary",
                                        help="Open it in the solver (like the History list)", on_click=_open_entry, args=(m["id"],))

    with tab_build:
        st.caption("Pick a set of solved problems and combine them into one Markdown document: "
                    "problem statements, derived equations, results, concept citations, and any "
                    "transfer-learning scenarios -- an actual paper trail instead of scattered "
                    "individually-loaded problems.")
        recent = history.list_recent(limit=50)
        if not recent:
            st.caption("No solved problems yet.")
            return
        options = {f"[{e['id']}] {e['problem_text'][:60]}": e["id"] for e in recent}
        selected_labels = st.multiselect("Select problems to include", list(options.keys()),
                                           key="journal_selected_problems")
        title = st.text_input("Journal title", value="Research Journal", key="journal_title")
        include_working = st.toggle("Include the full working", key="journal_include_working",
                                    help="Adds each problem's step-by-step solution and every verification check, not just the results and the checks that failed. "
                                         "The document gets longer. Applies when you press Generate journal.")
        if st.button("Generate journal", key="journal_generate_button") and selected_labels:
            entry_ids = [options[label] for label in selected_labels]
            row_by_id = {r["id"]: r for r in recent}
            entries = []
            for eid in entry_ids:
                loaded = history.load(eid)
                if loaded is None:
                    continue
                timestamp = row_by_id.get(eid, {}).get("timestamp", "")
                entries.append(build_journal_entry(eid, loaded, timestamp=timestamp))
            st.session_state["_journal_markdown"] = generate_journal_markdown(entries, title=title, include_working=include_working)
            st.toast(f"Journal '{title}' generated", icon="📔")

        journal_md = st.session_state.get("_journal_markdown")
        if journal_md:
            st.download_button("⬇️ Download journal (Markdown)", data=journal_md,
                                 file_name="research_journal.md", mime="text/markdown",
                                 key="journal_download")
            with st.expander("Preview"):
                st.markdown(journal_md)
