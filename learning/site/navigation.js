/** 管理响应式侧栏的展开状态，并兼容旧页面锚点。 */
const navigation = document.getElementById("study-navigation");
const library = document.getElementById("library");
const compact = matchMedia("(max-width: 740px)");

/** 按窗口宽度和当前锚点决定侧栏是否展开。 */
function fitNavigation() {
  navigation.open = !compact.matches || location.hash === "#library";
}

/** 将旧的架构、资料和 W6 锚点映射到现有导航。 */
function followLegacyHash() {
  if (location.pathname !== "/") return;
  if (location.hash === "#w6") {
    location.replace("/learn/w6/");
  } else if (location.hash === "#library") {
    navigation.open = true;
    library.open = true;
    library.scrollIntoView({ block: "nearest" });
    library.querySelector("summary").focus({ preventScroll: true });
  } else if (location.hash === "#architecture" && compact.matches) {
    navigation.open = false;
  }
}

fitNavigation();
compact.addEventListener("change", fitNavigation);
addEventListener("hashchange", followLegacyHash);
followLegacyHash();
