(() => {
  // Smooth tab transition fallback when cross-document @view-transition is unsupported
  const supportsViewTransition = typeof CSS !== "undefined"
    && CSS.supports
    && CSS.supports("view-transition-name: none");

  if (!supportsViewTransition) {
    document.addEventListener("click", (e) => {
      const link = e.target.closest("a.nav-tab, a.dock-item, a.hub-link-card");
      if (!link || link.target || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      const href = link.getAttribute("href");
      if (!href || href.startsWith("#") || href === location.pathname) return;
      e.preventDefault();
      document.body.classList.add("page-leaving");
      setTimeout(() => { location.href = href; }, 140);
    });
  }
})();
