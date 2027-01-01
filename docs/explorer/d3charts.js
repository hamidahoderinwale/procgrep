/* Shared D3 v7 chart module for the procgrep explorer and essay.
   Two reusable charts in the editorial palette: a log-x scatter and a log-x
   dot plot. Each is a pure function that mounts into a container element and
   returns nothing; data and options are passed in. Tufte-minimal: thin rules,
   direct series labels, no gridline clutter. Every chart is responsive via
   viewBox + preserveAspectRatio, carries role="img" + an aria-label, draws a
   hover tooltip with exact values, and accepts a value-label toggle.

   Loaded by reading this file at build time and inlining it into the generated
   page, so the explorer stays openable from file:// with only D3 from a CDN.
   Both builders define window.PROCGREP_PALETTE before this runs. */
(function (global) {
  "use strict";

  var PAL = global.PROCGREP_PALETTE || {
    paper: "#F7F5F2", ink: "#14110E", rule: "#d9d4cc", copper: "#CB4D20",
    blue: "#5692E5", teal: "#20A380", olive: "#585E53", gray: "#b7b1a7",
  };
  var MONO = '"Overused Grotesk","Helvetica Neue",Arial,sans-serif';

  // One shared tooltip element, positioned over the page on hover.
  var _tip = null;
  function tip() {
    if (_tip) return _tip;
    _tip = document.createElement("div");
    _tip.setAttribute("role", "status");
    _tip.style.cssText =
      "position:fixed;pointer-events:none;z-index:9999;opacity:0;" +
      "transition:opacity .08s;font-family:" + MONO + ";font-size:12px;" +
      "background:" + PAL.ink + ";color:" + PAL.paper + ";padding:5px 8px;" +
      "border-radius:3px;line-height:1.45;max-width:280px;box-shadow:0 1px 4px rgba(0,0,0,.25)";
    document.body.appendChild(_tip);
    return _tip;
  }
  function showTip(html, ev) {
    var t = tip();
    t.innerHTML = html;
    t.style.opacity = "1";
    moveTip(ev);
  }
  function moveTip(ev) {
    var t = tip(), pad = 14;
    var x = ev.clientX + pad, y = ev.clientY + pad;
    var r = t.getBoundingClientRect();
    if (x + r.width > window.innerWidth) x = ev.clientX - r.width - pad;
    if (y + r.height > window.innerHeight) y = ev.clientY - r.height - pad;
    t.style.left = x + "px";
    t.style.top = y + "px";
  }
  function hideTip() {
    if (_tip) _tip.style.opacity = "0";
  }

  // A small palette-styled checkbox that shows/hides value labels on all marks.
  function labelToggle(mount, onChange, initial) {
    var wrap = document.createElement("label");
    wrap.style.cssText =
      "display:inline-flex;align-items:center;gap:6px;cursor:pointer;" +
      "font-family:" + MONO + ";font-size:11px;color:" + PAL.olive + ";" +
      "user-select:none;margin:4px 0 2px";
    var box = document.createElement("input");
    box.type = "checkbox";
    box.checked = !!initial;
    box.style.cssText = "accent-color:" + PAL.copper + ";cursor:pointer";
    var txt = document.createElement("span");
    txt.textContent = "value labels";
    wrap.appendChild(box);
    wrap.appendChild(txt);
    box.addEventListener("change", function () { onChange(box.checked); });
    mount.appendChild(wrap);
    return box;
  }

  // Log-x scatter. points: [{name, x, y, color, r, valueLabel, tipHTML}].
  // opts: {ariaLabel, xLabel, yLabel, xTicks:[{v,label}], yTicks:[{v,label}],
  //        xDomain:[min,max], yDomain:[min,max], width, height, showLabels}.
  function logScatter(mount, points, opts) {
    opts = opts || {};
    var W = opts.width || 620, H = opts.height || 300;
    var m = { t: 16, r: 18, b: 46, l: 58 };
    var pw = W - m.l - m.r, ph = H - m.t - m.b;

    var host = d3.select(mount).html("");
    var svg = host.append("svg")
      .attr("viewBox", "0 0 " + W + " " + H)
      .attr("preserveAspectRatio", "xMidYMid meet")
      .attr("role", "img")
      .attr("aria-label", opts.ariaLabel || "scatter plot")
      .style("width", "100%")
      .style("max-width", W + "px")
      .style("height", "auto")
      .style("display", "block");

    var x = d3.scaleLog()
      .domain(opts.xDomain || d3.extent(points, function (p) { return p.x; }))
      .range([m.l, m.l + pw]);
    var y = d3.scaleLinear()
      .domain(opts.yDomain || [0, 1])
      .range([m.t + ph, m.t]);

    // y reference rules (thin), with mid emphasized if a chance line is wanted.
    (opts.yTicks || []).forEach(function (tk) {
      var yy = y(tk.v);
      svg.append("line")
        .attr("x1", m.l).attr("y1", yy).attr("x2", m.l + pw).attr("y2", yy)
        .attr("stroke", tk.emphasize ? "#d8b8b0" : "#ece7df")
        .attr("stroke-dasharray", tk.emphasize ? "3 3" : null);
      svg.append("text")
        .attr("x", m.l - 8).attr("y", yy + 3).attr("text-anchor", "end")
        .attr("font-family", MONO).attr("font-size", 10).attr("fill", PAL.olive)
        .text(tk.label);
    });
    (opts.xTicks || []).forEach(function (tk) {
      var xx = x(tk.v);
      svg.append("line")
        .attr("x1", xx).attr("y1", m.t).attr("x2", xx).attr("y2", m.t + ph)
        .attr("stroke", "#ece7df");
      svg.append("text")
        .attr("x", xx).attr("y", m.t + ph + 16).attr("text-anchor", "middle")
        .attr("font-family", MONO).attr("font-size", 10).attr("fill", PAL.olive)
        .text(tk.label);
    });
    if (opts.xLabel)
      svg.append("text")
        .attr("x", m.l + pw).attr("y", m.t + ph + 33).attr("text-anchor", "end")
        .attr("font-family", MONO).attr("font-size", 10).attr("fill", PAL.olive)
        .text(opts.xLabel);
    if (opts.yLabel)
      svg.append("text")
        .attr("x", 14).attr("y", m.t + ph / 2)
        .attr("transform", "rotate(-90 14 " + (m.t + ph / 2) + ")")
        .attr("text-anchor", "middle")
        .attr("font-family", MONO).attr("font-size", 10).attr("fill", PAL.olive)
        .text(opts.yLabel);

    var marks = svg.append("g").selectAll("circle").data(points).join("circle")
      .attr("cx", function (p) { return x(p.x); })
      .attr("cy", function (p) { return y(p.y); })
      .attr("r", function (p) { return p.r || 4; })
      .attr("fill", function (p) { return p.color || PAL.teal; })
      .style("cursor", "pointer")
      .on("mouseenter", function (ev, p) { showTip(p.tipHTML, ev); })
      .on("mousemove", moveTip)
      .on("mouseleave", hideTip);
    marks.append("title").text(function (p) { return p.title || p.name; });

    // Series labels (fixed editorial annotations) drawn as <text>.
    (opts.seriesLabels || []).forEach(function (sl) {
      svg.append("text")
        .attr("x", sl.x).attr("y", sl.y)
        .attr("text-anchor", sl.anchor || "start")
        .attr("font-family", MONO).attr("font-size", 11).attr("fill", sl.color)
        .text(sl.text);
    });

    // Per-mark value labels, toggled on/off as a group.
    var vlabels = svg.append("g").attr("class", "vlabels")
      .selectAll("text").data(points).join("text")
      .attr("x", function (p) { return x(p.x) + (p.r || 4) + 4; })
      .attr("y", function (p) { return y(p.y) + 3; })
      .attr("font-family", MONO).attr("font-size", 10)
      .attr("fill", function (p) { return p.color || PAL.teal; })
      .text(function (p) { return p.valueLabel; });

    function setLabels(on) { vlabels.style("display", on ? null : "none"); }
    setLabels(!!opts.showLabels);
    labelToggle(mount, setLabels, !!opts.showLabels);
  }

  // Log-x dot plot. rows: [{label, x, color, valueLabel, tipHTML}].
  // opts: {ariaLabel, xLabel, xTicks, xDomain, width, height, rowHeight, showLabels}.
  function logDotPlot(mount, rows, opts) {
    opts = opts || {};
    var m = { t: 18, r: 70, b: 44, l: 250 };
    var rh = opts.rowHeight || 38;
    var W = opts.width || 640;
    var ph = rows.length * rh;
    var H = m.t + ph + m.b;
    var pw = W - m.l - m.r;

    var host = d3.select(mount).html("");
    var svg = host.append("svg")
      .attr("viewBox", "0 0 " + W + " " + H)
      .attr("preserveAspectRatio", "xMidYMid meet")
      .attr("role", "img")
      .attr("aria-label", opts.ariaLabel || "dot plot")
      .style("width", "100%")
      .style("max-width", W + "px")
      .style("height", "auto")
      .style("display", "block");

    var xmin = opts.xDomain ? opts.xDomain[0] : d3.min(rows, function (d) { return d.x; });
    var x = d3.scaleLog()
      .domain(opts.xDomain || [xmin, d3.max(rows, function (d) { return d.x; })])
      .range([m.l, m.l + pw])
      .clamp(true);

    (opts.xTicks || []).forEach(function (tk) {
      var xx = x(tk.v);
      svg.append("line")
        .attr("x1", xx).attr("y1", m.t).attr("x2", xx).attr("y2", m.t + ph)
        .attr("stroke", "#ece7df");
      svg.append("text")
        .attr("x", xx).attr("y", m.t + ph + 16).attr("text-anchor", "middle")
        .attr("font-family", MONO).attr("font-size", 10).attr("fill", PAL.olive)
        .text(tk.label);
    });
    if (opts.xLabel)
      svg.append("text")
        .attr("x", m.l + pw).attr("y", m.t + ph + 33).attr("text-anchor", "end")
        .attr("font-family", MONO).attr("font-size", 10).attr("fill", PAL.olive)
        .text(opts.xLabel);

    var g = svg.append("g").selectAll("g").data(rows).join("g")
      .attr("transform", function (d, i) {
        return "translate(0," + (m.t + (i + 0.5) / rows.length * ph) + ")";
      });
    g.append("text")
      .attr("x", m.l - 10).attr("y", 3).attr("text-anchor", "end")
      .attr("font-family", MONO).attr("font-size", 10).attr("fill", PAL.ink)
      .text(function (d) { return d.label; });
    g.append("line")
      .attr("x1", x(xmin)).attr("y1", 0).attr("x2", function (d) { return x(d.x); }).attr("y2", 0)
      .attr("stroke", PAL.rule);
    g.append("circle")
      .attr("cx", function (d) { return x(d.x); }).attr("cy", 0).attr("r", 5)
      .attr("fill", function (d) { return d.color; })
      .style("cursor", "pointer")
      .on("mouseenter", function (ev, d) { showTip(d.tipHTML, ev); })
      .on("mousemove", moveTip)
      .on("mouseleave", hideTip)
      .append("title").text(function (d) { return d.title || d.label; });

    var vlabels = g.append("text").attr("class", "vlabel")
      .attr("x", function (d) { return x(d.x) + 9; }).attr("y", 3)
      .attr("font-family", MONO).attr("font-size", 10)
      .attr("fill", function (d) { return d.color; })
      .text(function (d) { return d.valueLabel; });

    function setLabels(on) { vlabels.style("display", on ? null : "none"); }
    setLabels(opts.showLabels !== false);
    labelToggle(mount, setLabels, opts.showLabels !== false);
  }

  /* Linear horizontal bar chart. Each row is either a point value (a bar from
     zero) or a range band (lo to hi, drawn translucent). Hover shows the tip,
     and a checkbox toggles the value labels, matching the other charts. */
  function barChart(mount, rows, opts) {
    opts = opts || {};
    var m = { t: 18, r: 64, b: 52, l: opts.labelWidth || 210 };
    var rh = opts.rowHeight || 34;
    var W = opts.width || 660;
    var ph = rows.length * rh;
    var H = m.t + ph + m.b;
    var pw = W - m.l - m.r;
    var xmax = opts.xMax || d3.max(rows, function (d) {
      return d.hi != null ? d.hi : d.value;
    });

    var host = d3.select(mount).html("");
    var svg = host.append("svg")
      .attr("viewBox", "0 0 " + W + " " + H)
      .attr("preserveAspectRatio", "xMidYMid meet")
      .attr("role", "img")
      .attr("aria-label", opts.ariaLabel || "bar chart")
      .style("width", "100%")
      .style("max-width", W + "px")
      .style("height", "auto")
      .style("display", "block");

    var x = d3.scaleLinear().domain([0, xmax]).range([m.l, m.l + pw]);

    (opts.xTicks || x.ticks(5)).forEach(function (tk) {
      var v = typeof tk === "object" ? tk.v : tk;
      var lab = typeof tk === "object" ? tk.label : String(tk);
      var xx = x(v);
      svg.append("line")
        .attr("x1", xx).attr("y1", m.t).attr("x2", xx).attr("y2", m.t + ph)
        .attr("stroke", "#ece7df");
      svg.append("text")
        .attr("x", xx).attr("y", m.t + ph + 16).attr("text-anchor", "middle")
        .attr("font-family", MONO).attr("font-size", 10).attr("fill", PAL.olive)
        .text(lab);
    });
    if (opts.xLabel)
      svg.append("text")
        .attr("x", m.l + pw).attr("y", m.t + ph + 34).attr("text-anchor", "end")
        .attr("font-family", MONO).attr("font-size", 10).attr("fill", PAL.olive)
        .text(opts.xLabel);

    var bh = (ph / rows.length) * 0.55;
    var g = svg.append("g").selectAll("g").data(rows).join("g")
      .attr("transform", function (d, i) {
        return "translate(0," + (m.t + (i + 0.5) / rows.length * ph) + ")";
      });
    g.append("text")
      .attr("x", m.l - 10).attr("y", 3).attr("text-anchor", "end")
      .attr("font-family", MONO).attr("font-size", 10).attr("fill", PAL.ink)
      .text(function (d) { return d.label; });
    g.append("rect")
      .attr("x", function (d) { return d.hi != null ? x(d.lo) : m.l; })
      .attr("y", -bh / 2)
      .attr("width", function (d) {
        return d.hi != null ? x(d.hi) - x(d.lo) : x(d.value) - m.l;
      })
      .attr("height", bh)
      .attr("fill", function (d) { return d.color; })
      .attr("opacity", function (d) { return d.hi != null ? 0.45 : 1; })
      .style("cursor", "pointer")
      .on("mouseenter", function (ev, d) { showTip(d.tipHTML, ev); })
      .on("mousemove", moveTip)
      .on("mouseleave", hideTip)
      .append("title").text(function (d) { return d.title || d.label; });

    var vlabels = g.append("text").attr("class", "vlabel")
      .attr("x", function (d) {
        return (d.hi != null ? x(d.hi) : x(d.value)) + 8;
      })
      .attr("y", 3)
      .attr("font-family", MONO).attr("font-size", 10)
      .attr("fill", function (d) { return d.hi != null ? PAL.olive : d.color; })
      .text(function (d) { return d.valueLabel; });

    function setLabels(on) { vlabels.style("display", on ? null : "none"); }
    setLabels(opts.showLabels !== false);
    labelToggle(mount, setLabels, opts.showLabels !== false);

    (opts.legend || []).forEach(function (lg, i) {
      var lx = m.l + i * 150;
      svg.append("rect").attr("x", lx).attr("y", H - 12).attr("width", 10)
        .attr("height", 10).attr("fill", lg.color);
      svg.append("text").attr("x", lx + 15).attr("y", H - 3)
        .attr("font-family", MONO).attr("font-size", 10).attr("fill", PAL.olive)
        .text(lg.label);
    });
  }

  /* Grouped box-and-whisker plot, faceted into panels. Each box carries its
     own summary stats (q1, med, q3, mean, lo, hi); nothing is recomputed here.
     Boxes are an IQR rect with a median line, 5 to 95 percent whiskers, and a
     mean label that the value-label toggle shows or hides. Hover shows the tip. */
  function boxPlot(mount, boxes, opts) {
    opts = opts || {};
    var uniq = function (key) {
      var seen = [];
      boxes.forEach(function (b) { if (seen.indexOf(b[key]) < 0) seen.push(b[key]); });
      return seen;
    };
    var panels = opts.panels || uniq("panel");
    var groups = opts.groups || uniq("group");
    var m = { t: 26, r: 14, b: 42, l: 48 };
    var W = opts.width || 520;
    var H = opts.height || 270;
    var gap = opts.panelGap || 30;
    var ph = H - m.t - m.b;
    var avail = W - m.l - m.r - gap * (panels.length - 1);
    var panelW = avail / panels.length;

    var host = d3.select(mount).html("");
    var svg = host.append("svg")
      .attr("viewBox", "0 0 " + W + " " + H)
      .attr("preserveAspectRatio", "xMidYMid meet")
      .attr("role", "img")
      .attr("aria-label", opts.ariaLabel || "box plot")
      .style("width", "100%")
      .style("max-width", W + "px")
      .style("height", "auto")
      .style("display", "block");

    var y = d3.scaleLinear().domain(opts.yDomain || [0, 1]).range([m.t + ph, m.t]);

    (opts.yTicks || y.ticks(5)).forEach(function (tk) {
      var yy = y(tk);
      svg.append("line")
        .attr("x1", m.l).attr("y1", yy).attr("x2", W - m.r).attr("y2", yy)
        .attr("stroke", "#ece7df");
      svg.append("text")
        .attr("x", m.l - 8).attr("y", yy + 3).attr("text-anchor", "end")
        .attr("font-family", MONO).attr("font-size", 10).attr("fill", PAL.olive)
        .text(tk);
    });
    if (opts.yLabel)
      svg.append("text")
        .attr("transform", "translate(12," + (m.t + ph / 2) + ") rotate(-90)")
        .attr("text-anchor", "middle")
        .attr("font-family", MONO).attr("font-size", 10).attr("fill", PAL.olive)
        .text(opts.yLabel);

    var vlabelSel = [];
    panels.forEach(function (panel, pi) {
      var x0 = m.l + pi * (panelW + gap);
      svg.append("text")
        .attr("x", x0 + panelW / 2).attr("y", m.t - 12).attr("text-anchor", "middle")
        .attr("font-family", MONO).attr("font-size", 11).attr("fill", PAL.ink)
        .text(panel);
      var band = d3.scaleBand().domain(groups).range([x0, x0 + panelW]).padding(0.4);
      var bw = Math.min(band.bandwidth(), 36);

      groups.forEach(function (group) {
        var b = boxes.filter(function (d) {
          return d.panel === panel && d.group === group;
        })[0];
        if (!b) return;
        var cx = band(group) + band.bandwidth() / 2;
        var g = svg.append("g").style("cursor", "pointer")
          .on("mouseenter", function (ev) { showTip(b.tipHTML, ev); })
          .on("mousemove", moveTip)
          .on("mouseleave", hideTip);
        // whiskers
        g.append("line").attr("x1", cx).attr("x2", cx)
          .attr("y1", y(b.hi)).attr("y2", y(b.q3)).attr("stroke", b.color).attr("stroke-width", 1.4);
        g.append("line").attr("x1", cx).attr("x2", cx)
          .attr("y1", y(b.q1)).attr("y2", y(b.lo)).attr("stroke", b.color).attr("stroke-width", 1.4);
        g.append("line").attr("x1", cx - bw / 4).attr("x2", cx + bw / 4)
          .attr("y1", y(b.hi)).attr("y2", y(b.hi)).attr("stroke", b.color).attr("stroke-width", 1.4);
        g.append("line").attr("x1", cx - bw / 4).attr("x2", cx + bw / 4)
          .attr("y1", y(b.lo)).attr("y2", y(b.lo)).attr("stroke", b.color).attr("stroke-width", 1.4);
        // IQR box
        g.append("rect").attr("x", cx - bw / 2).attr("y", y(b.q3))
          .attr("width", bw).attr("height", Math.max(1, y(b.q1) - y(b.q3)))
          .attr("fill", b.color).attr("opacity", 0.82);
        // median
        g.append("line").attr("x1", cx - bw / 2).attr("x2", cx + bw / 2)
          .attr("y1", y(b.med)).attr("y2", y(b.med)).attr("stroke", PAL.paper).attr("stroke-width", 1.6);
        // group label under axis
        g.append("text").attr("x", cx).attr("y", m.t + ph + 16).attr("text-anchor", "middle")
          .attr("font-family", MONO).attr("font-size", 10).attr("fill", PAL.olive)
          .text(b.group);
        // mean label
        vlabelSel.push(g.append("text").attr("class", "vlabel")
          .attr("x", cx).attr("y", y(b.q3) - 7).attr("text-anchor", "middle")
          .attr("font-family", MONO).attr("font-size", 9).attr("font-weight", "normal")
          .attr("fill", PAL.ink).text(b.mean.toFixed(2)).node());
      });
    });

    function setLabels(on) {
      vlabelSel.forEach(function (n) { n.style.display = on ? null : "none"; });
    }
    setLabels(opts.showLabels !== false);
    labelToggle(mount, setLabels, opts.showLabels !== false);
  }

  /* Square divergence matrix as a heatmap. Takes ordered labels and a values
     grid (values[i][j]); cells carry a single-hue teal ramp from 0 to vmax,
     matching the static fig_jsd_matrix_full_canonical. Hover shows the exact
     pair value; the value-label toggle prints each cell's number. */
  function matrix(mount, labels, values, opts) {
    opts = opts || {};
    var n = labels.length;
    var W = opts.width || 560;
    var m = { t: 26, r: 70, b: opts.bottom || 96, l: opts.labelWidth || 96 };
    var grid = W - m.l - m.r;
    var H = m.t + grid + m.b;
    var vmax = opts.vmax || d3.max(values, function (row) { return d3.max(row); });
    var ramp = d3.scaleLinear().domain([0, vmax]).range(["#dcebe5", "#16544b"]);
    var fmt = opts.format || function (v) { return v.toFixed(3); };

    var host = d3.select(mount).html("");
    var svg = host.append("svg")
      .attr("viewBox", "0 0 " + W + " " + H)
      .attr("preserveAspectRatio", "xMidYMid meet")
      .attr("role", "img")
      .attr("aria-label", opts.ariaLabel || "divergence matrix")
      .style("width", "100%").style("max-width", W + "px")
      .style("height", "auto").style("display", "block");

    var cell = grid / n;
    if (opts.title)
      svg.append("text").attr("x", m.l).attr("y", 16)
        .attr("font-family", MONO).attr("font-size", 11).attr("fill", PAL.ink)
        .text(opts.title);

    var vlabels = [];
    for (var i = 0; i < n; i++) {
      for (var j = 0; j < n; j++) {
        var v = values[i][j];
        var x0 = m.l + j * cell, y0 = m.t + i * cell;
        var tip = "<b>" + labels[i] + " &harr; " + labels[j] + "</b><br>action-mix JSD <b>" + fmt(v) + "</b>";
        svg.append("rect")
          .attr("x", x0).attr("y", y0).attr("width", cell).attr("height", cell)
          .attr("fill", i === j ? "#eef4f0" : ramp(v))
          .attr("stroke", PAL.paper).attr("stroke-width", 1.5)
          .style("cursor", "pointer")
          .on("mouseenter", (function (h) { return function (ev) { showTip(h, ev); }; })(tip))
          .on("mousemove", moveTip).on("mouseleave", hideTip)
          .append("title").text(labels[i] + " vs " + labels[j] + ": " + fmt(v));
        if (i !== j)
          vlabels.push(svg.append("text").attr("class", "vlabel")
            .attr("x", x0 + cell / 2).attr("y", y0 + cell / 2 + 3).attr("text-anchor", "middle")
            .attr("font-family", MONO).attr("font-size", 10)
            .attr("fill", v > vmax * 0.55 ? PAL.paper : PAL.ink)
            .text(fmt(v)).node());
      }
      svg.append("text")
        .attr("x", m.l - 8).attr("y", m.t + i * cell + cell / 2 + 3).attr("text-anchor", "end")
        .attr("font-family", MONO).attr("font-size", 10).attr("fill", PAL.ink)
        .text(labels[i]);
      svg.append("text")
        .attr("x", m.l + i * cell + cell / 2).attr("y", m.t + grid + 14)
        .attr("text-anchor", "end").attr("font-family", MONO).attr("font-size", 10)
        .attr("fill", PAL.olive)
        .attr("transform", "rotate(-30," + (m.l + i * cell + cell / 2) + "," + (m.t + grid + 14) + ")")
        .text(labels[i]);
    }

    var lx = m.l + grid + 18, lh = grid * 0.7, ly = m.t + (grid - lh) / 2;
    var gid = "mgrad";
    var defs = svg.append("defs").append("linearGradient")
      .attr("id", gid).attr("x1", "0").attr("y1", "1").attr("x2", "0").attr("y2", "0");
    defs.append("stop").attr("offset", "0%").attr("stop-color", ramp(0));
    defs.append("stop").attr("offset", "100%").attr("stop-color", ramp(vmax));
    svg.append("rect").attr("x", lx).attr("y", ly).attr("width", 12).attr("height", lh)
      .attr("fill", "url(#" + gid + ")");
    [0, vmax].forEach(function (t, k) {
      svg.append("text").attr("x", lx + 16).attr("y", k === 0 ? ly + lh : ly + 4)
        .attr("font-family", MONO).attr("font-size", 9).attr("fill", PAL.olive).text(fmt(t));
    });
    svg.append("text").attr("x", lx).attr("y", ly - 8)
      .attr("font-family", MONO).attr("font-size", 10).attr("fill", PAL.ink)
      .text(opts.unit || "JSD");

    function setLabels(on) {
      vlabels.forEach(function (node) { node.style.display = on ? null : "none"; });
    }
    setLabels(opts.showLabels !== false);
    labelToggle(mount, setLabels, opts.showLabels !== false);
  }

  global.ProcgrepCharts = {
    logScatter: logScatter, logDotPlot: logDotPlot, barChart: barChart,
    boxPlot: boxPlot, matrix: matrix, palette: PAL,
    labelToggle: labelToggle, showTip: showTip, moveTip: moveTip, hideTip: hideTip,
  };
})(window);
