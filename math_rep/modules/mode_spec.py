"""The declaration of one app mode. No imports of its own modules, so any file can use it without circularity."""
from dataclasses import dataclass

PACKAGE = "math_rep"


def import_path(module: str) -> str:
    """The name to import a mode's page module by. A ModeSpec names built-in pages by their short id inside the package (\"ui.discover\", the id the
    sidebar, the router and the \"What next?\" bar all use); a plugin's own page keeps its \"plugins.<file>\" name."""
    return module if module.startswith(("plugins.", f"{PACKAGE}.")) else f"{PACKAGE}.{module}"

# The sidebar sections, in the order they are shown. A mode whose `group` is not listed here gets a section of its own after these.
GROUP_ORDER: tuple[str, ...] = ("Solve", "Science", "Simulation labs", "Tools")
DEFAULT_GROUP = "Tools"


@dataclass(frozen=True)
class ModeSpec:
    """Everything the app needs to know about a mode, declared in ONE place (its own file).

    label         the exact text shown in the sidebar and used as the mode's identity (emoji + name)
    keywords      words the command palette and the "Ask anything" router match against, beyond the label
    module        dotted path, inside the math_rep package, of the module holding the page function (e.g. "ui.discover"); "" for the default page,
                  which app.py renders when no other page matches
    function      the page function's name in that module
    needs_client  True if the page takes the LM Studio client as its argument (it talks to the model)
    order         position in the sidebar: lower comes first. Built-in modes are spaced by 10 so a new one can slot
                  between two others without renumbering anything; plugins default to the end
    group         the sidebar section the mode is listed under: one of GROUP_ORDER ("Solve", "Science", "Simulation labs",
                  "Tools"), or a name of your own, which gets a section after those. Within a section the order is `order`
    """
    label: str
    keywords: tuple[str, ...] = ()
    module: str = ""
    function: str = ""
    needs_client: bool = False
    order: int = 5000
    group: str = DEFAULT_GROUP

    def problems(self) -> list[str]:
        """What is wrong with this spec (empty if it is fine)."""
        out = []
        if not isinstance(self.label, str) or not self.label.strip():
            out.append("label must be a non-empty string")
        if not isinstance(self.keywords, tuple) or not all(isinstance(k, str) and k.strip() for k in self.keywords):
            out.append("keywords must be a tuple of non-empty strings")
        if not isinstance(self.module, str) or not isinstance(self.function, str):
            out.append("module and function must be strings")
        elif bool(self.module) != bool(self.function):
            out.append("module and function must be given together (or both left empty for the default page)")
        elif self.module and not all(part.isidentifier() for part in self.module.split(".")):
            out.append(f"'{self.module}' is not a dotted module path")
        elif self.function and not self.function.isidentifier():
            out.append(f"'{self.function}' is not a function name")
        if not isinstance(self.needs_client, bool):
            out.append("needs_client must be True or False")
        if isinstance(self.order, bool) or not isinstance(self.order, int):
            out.append("order must be an integer")
        if not isinstance(self.group, str) or not self.group.strip():
            out.append("group must be a non-empty string")
        return out
