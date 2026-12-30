export function castPicker(cast, current, onChoose) {
  const modal = document.getElementById("roster");
  const grid = document.getElementById("grid");
  document.getElementById("cast").onclick = () => {
    if (!grid.childElementCount) {
      cast.forEach(([id, name, outfit], i) => {
        const button = document.createElement("button");
        button.title = outfit;
        button.setAttribute("aria-label", name + ", " + outfit);
        const image = new Image();
        image.alt = "";
        image.src = "/cast/" + id + ".webp";
        const label = document.createElement("span");
        label.textContent = name;
        const number = document.createElement("b");
        number.textContent = String(i + 1).padStart(2, "0");
        button.append(image, number, label);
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
