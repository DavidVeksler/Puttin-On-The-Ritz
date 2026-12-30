export function castPicker(cast, current, onChoose) {
  const modal = document.getElementById("roster");
  const grid = document.getElementById("grid");
  const full = document.getElementById("full-body");
  full.onclick = () => {
    const on = modal.classList.toggle("bodies");
    full.setAttribute("aria-pressed", String(on));
    modal.scrollTop = 0;
  };
  document.getElementById("cast").onclick = () => {
    if (!grid.childElementCount) {
      cast.forEach(([id, name, outfit], i) => {
        const button = document.createElement("button");
        button.title = outfit;
        button.setAttribute("aria-label", name + ", " + outfit);
        const face = new Image();
        face.className = "face";
        face.alt = "";
        face.src = "/cast/" + id + ".webp";
        // A hidden lazy picture is fetched once the toggle first shows it.
        const body = new Image(368, 728);
        body.className = "body";
        body.alt = "";
        body.loading = "lazy";
        body.src = "/cast/full/" + id + ".avif";
        const label = document.createElement("span");
        label.textContent = name;
        const number = document.createElement("b");
        number.textContent = String(i + 1).padStart(2, "0");
        button.append(face, body, number, label);
        button.onclick = () => {
          modal.close();
          onChoose(i);
        };
        grid.append(button);
      });
    }
    Array.from(grid.children).forEach((el, i) =>
      el.setAttribute("aria-current", String(i === current())),
    );
    modal.showModal();
    modal.scrollTop = 0;
  };
  document.getElementById("dismiss").onclick = () => modal.close();
  modal.onclick = (e) => {
    if (e.target === modal) {
      const r = modal.getBoundingClientRect();
      if (
        e.clientX < r.left ||
        e.clientX > r.right ||
        e.clientY < r.top ||
        e.clientY > r.bottom
      )
        modal.close();
    }
  };
  return modal;
}
