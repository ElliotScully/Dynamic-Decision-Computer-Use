// Helpers prepended to every bug's `js` patch (see ddcu.bench.bugs). They run before the page's
// own scripts, so everything that needs the DOM waits for it. Handlers are capture-phase
// listeners on document, so they see events before the app does.
(function () {
  var closest = function (e, sel) { return e.target && e.target.closest ? e.target.closest(sel) : null; };
  var ready = function (fn) {
    if (document.readyState !== 'loading') fn(); else document.addEventListener('DOMContentLoaded', fn);
  };
  var proxying = false;
  window.ddcuBug = {
    ready: ready,
    // Run fn(event, element) when an event hits an element matching sel.
    on: function (sel, fn, events) {
      (events || ['click']).forEach(function (type) {
        document.addEventListener(type, function (e) {
          var el = closest(e, sel);
          if (el && !proxying) fn(e, el);
        }, true);
      });
    },
    // Click el on the app's behalf, without triggering this file's own handlers again.
    proxyClick: function (el) {
      if (!el) return;
      proxying = true;
      try { el.click(); } finally { proxying = false; }
    },
    // Swallow only the given key on elements matching sel (typing still works).
    swallowKey: function (sel, key) {
      this.on(sel, function (e) {
        if (e.key === key) { e.stopImmediatePropagation(); e.preventDefault(); }
      }, ['keydown', 'keypress', 'keyup']);
    },
    // The control does nothing: events on it never reach the app.
    swallow: function (sel, events) {
      this.on(sel, function (e) { e.stopImmediatePropagation(); e.preventDefault(); }, events);
    },
    // Clicking sel clicks another element instead (the app acts on the wrong thing).
    clickOther: function (sel, otherSel, nth) {
      this.on(sel, function (e) {
        e.stopImmediatePropagation(); e.preventDefault();
        ddcuBug.proxyClick(document.querySelectorAll(otherSel)[nth || 0]);
      });
    },
    // Navigate somewhere else when sel is clicked.
    redirect: function (sel, hash) {
      this.on(sel, function (e) { e.stopImmediatePropagation(); e.preventDefault(); location.href = hash; });
    },
    // The app's handler runs, then an uncaught exception follows.
    throwAfter: function (sel, events) {
      this.on(sel, function () {
        setTimeout(function () { throw new TypeError("Cannot read properties of undefined (reading 'id')"); }, 0);
      }, events);
    },
    // The app's handler runs, and a backend call it makes fails with this status.
    failBackend: function (sel, status, events) {
      this.on(sel, function () { fetch('/__fault/' + status, {method: 'POST'}); }, events);
    },
    // Rewrite the response JSON of fetch calls whose URL contains urlPart (and method).
    mapResponse: function (urlPart, method, fn) {
      var real = window.fetch;
      window.fetch = function (input, init) {
        var url = typeof input === 'string' ? input : input.url;
        var verb = ((init && init.method) || (input && input.method) || 'GET').toUpperCase();
        var p = real.apply(this, arguments);
        if (url.indexOf(urlPart) < 0 || verb !== method) return p;
        return p.then(function (res) {
          return res.clone().json().then(function (data) {
            return new Response(JSON.stringify(fn(data) || data), {status: res.status, headers: res.headers});
          }).catch(function () { return res; });
        });
      };
    },
    // Rewrite the JSON body of fetch calls whose URL contains urlPart (and method).
    mapRequest: function (urlPart, method, fn) {
      var real = window.fetch;
      window.fetch = function (input, init) {
        var url = typeof input === 'string' ? input : input.url;
        if (url.indexOf(urlPart) >= 0 && init && (init.method || 'GET').toUpperCase() === method && init.body) {
          init = Object.assign({}, init, {body: JSON.stringify(fn(JSON.parse(init.body)) || JSON.parse(init.body))});
        }
        return real.call(this, input, init);
      };
    },
    // Redirect fetch calls whose URL contains `from` to a URL with `to` in its place.
    rewriteUrl: function (from, to) {
      var real = window.fetch;
      window.fetch = function (input, init) {
        if (typeof input === 'string' && input.indexOf(from) >= 0) input = input.replace(from, to);
        return real.call(this, input, init);
      };
    },
    // Replace the text (or HTML) of elements matching sel by fn(current) each time the app renders them.
    rewrite: function (sel, fn, html) {
      ready(function () {
        var written = new WeakMap();
        var apply = function () {
          document.querySelectorAll(sel).forEach(function (el) {
            var now = html ? el.innerHTML : el.textContent;
            if (written.get(el) === now) return;
            var next = fn(now);
            written.set(el, next);
            if (html) el.innerHTML = next; else el.textContent = next;
          });
        };
        new MutationObserver(apply).observe(document.body, {childList: true, subtree: true, characterData: true});
        apply();
      });
    },
    // Let the first `allowed` distinct renders of sel through, then keep showing that content.
    stale: function (sel, allowed) {
      ready(function () {
        var saved = null, last = null, changes = 0, busy = false;
        new MutationObserver(function () {
          var el = document.querySelector(sel);
          if (busy || !el) return;
          var now = el.innerHTML;
          if (now === last || !now.trim()) return;
          if (changes >= allowed) {
            busy = true; el.innerHTML = saved; last = saved; busy = false;
            return;
          }
          changes++; last = saved = now;
        }).observe(document.body, {childList: true, subtree: true, characterData: true});
      });
    },
    // Put an invisible element over the one matching sel, so it looks fine but takes no clicks.
    cover: function (sel) {
      ready(function () {
        var place = function () {
          var target = document.querySelector(sel);
          if (!target) return setTimeout(place, 30);
          var r = target.getBoundingClientRect();
          var d = document.createElement('div');
          d.style.cssText = 'position:fixed;z-index:99999;background:rgba(255,255,255,0.01);left:' +
            r.left + 'px;top:' + r.top + 'px;width:' + r.width + 'px;height:' + r.height + 'px';
          document.body.appendChild(d);
        };
        place();
      });
    },
  };
})();
