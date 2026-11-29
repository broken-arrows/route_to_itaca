/* dendry
 * http://github.com/idmillington/dendry
 *
 * MIT License
 */
/*jshint indent:2 */
(function () {
  "use strict";

  var storageNamespace = require("./persistence").storageNamespace;
  var localization = require("./localization");
  var contentHTML = require("./ui/content/html");

  // To avoid the need to include any utility libraries when this is
  // used in a browser, define some helper functions we'd normally
  // rely on libraries for.

  var assert = function (mustBeTrue) {
    /* istanbul ignore if */
    if (!mustBeTrue) {
      throw new Error("Assertion failed.");
    }
  };

  var each = function (array, fn) {
    for (var i = 0; i < array.length; ++i) {
      fn(array[i]);
    }
  };

  var objEach = function (obj, fn) {
    for (var key in obj) {
      fn(key, obj[key]);
    }
  };

  var merge = function () {
    var result = {};
    for (var i = 0; i < arguments.length; ++i) {
      var obj = arguments[i];
      for (var key in obj) {
        result[key] = obj[key];
      }
    }
    return result;
  };

  // Credit: Taken from Lodash (MIT License). See CREDITS.
  var isObject = function (value) {
    var type = typeof value;
    return type === "function" || (value && type === "object") || false;
  };

  var makeFunctionFromSource = function (source) {
    source = source.trim();
    /*jshint -W054 */
    // 'G' is the GAME LIB (see DendryEngine.setGameLib): the game's own code,
    // handed to the engine by whichever UI is running it. Content calls
    // `G.engineTick(Q)` instead of `window.engineTick(Q)` — so a scene never
    // depends on a browser global, and therefore never depends on a UI.
    var fn = new Function("state", "Q", "G", source);
    /*jshint +W054 */
    fn.source = source;
    return fn;
  };

  // ── Scene-code error reporting ──────────────────────────────────────────
  // The three swallow sites below (actions / predicates / expressions) all
  // still swallow — a single broken block must NOT crash the whole game — but
  // they no longer hide WHAT broke. `logCodeError` resolves the throw back to
  // the exact line of the block's OWN source, prints it with a caret, and
  // drops the fixed engine/jQuery frames below it, which carry no information.
  // Before this, a runtime throw in a scene block was an anonymous
  // `console.warn` with no scene id; then (2026-07-20) a named message that
  // still pointed at the whole block — useless for a 556-line `on-arrival`.
  //
  // Everything here runs INSIDE a catch handler, so it must never throw: a
  // throwing catch handler turns the swallow into a re-throw. `logCodeError`
  // wraps its whole body and degrades to the previous flat message on any
  // internal failure.

  // Stack frames that sit inside a `new Function` body. Anchored on purpose:
  // V8 embeds the DEFINING location in the same frame — "at eval (eval at
  // makeFunctionFromSource (…/engine.js:57:14), <anonymous>:83:28)" — and a
  // Windows path carries a drive-letter colon, so a bare /:(\d+):(\d+)/ would
  // silently resolve every error to the same wrong line. Firefox's shape is
  // "anonymous@…/core.js line 58 > Function:83:28".
  var GENERATED_FRAME_RE =
    /(?:<anonymous>|Function code|Function):(\d+):(\d+)/g;

  // Lines of a stack that look like frames. V8 puts "Error: message" on line
  // 0 and SpiderMonkey doesn't; rather than sniff for it, we rebuild the
  // header ourselves and keep only frame-shaped lines.
  var stackFrames = function (stack) {
    var lines = String(stack || "").split("\n");
    var frames = [];
    for (var i = 0; i < lines.length; ++i) {
      if (/^\s*at\s/.test(lines[i]) || lines[i].indexOf("@") >= 0) {
        frames.push(lines[i].trim());
      }
    }
    return frames;
  };

  // The innermost frame inside a generated function. Stacks are
  // innermost-first in both V8 and SpiderMonkey, so that is the first match;
  // within a frame we take the LAST match, guarding the embedded-location
  // shape above from the other direction.
  var findCodeFrame = function (stack) {
    var frames = stackFrames(stack);
    for (var i = 0; i < frames.length; ++i) {
      var match,
        last = null;
      GENERATED_FRAME_RE.lastIndex = 0;
      while ((match = GENERATED_FRAME_RE.exec(frames[i])) !== null) {
        last = match;
      }
      if (last) {
        return {
          frames: frames,
          frameIndex: i,
          line: parseInt(last[1], 10),
          column: parseInt(last[2], 10),
        };
      }
    }
    return null;
  };

  // How many lines the `new Function` wrapper adds above the body — PROBED at
  // load, not hardcoded, because the wrapper's shape ("function
  // anonymous(state,Q,G" / ") {" / body…) is a runtime implementation detail,
  // not a spec guarantee. The probe is built through makeFunctionFromSource
  // itself, so it is constructed exactly like every real block. V8 and
  // SpiderMonkey both report line 3 for a throw on source line 1 ⇒ offset 2.
  var BODY_LINE_OFFSET = (function () {
    try {
      makeFunctionFromSource('throw new Error("dendry-probe");')();
    } catch (err) {
      var frame = findCodeFrame(err && err.stack);
      if (frame && frame.line > 0) {
        return frame.line - 1;
      }
    }
    return 2;
  })();

  var repeat = function (str, n) {
    var out = "";
    for (var i = 0; i < n; ++i) {
      out += str;
    }
    return out;
  };

  var padStart = function (value, width) {
    var str = String(value);
    return str.length >= width ? str : repeat(" ", width - str.length) + str;
  };

  // The failing line with ±1 line of context and a caret under the column.
  // Returns null when the line is out of range, which routes logCodeError to
  // its fallback rather than printing a confidently wrong excerpt.
  var MAX_EXCERPT_LINE = 200;
  var excerpt = function (source, line, column) {
    var lines = String(source).split("\n");
    if (!(line >= 1 && line <= lines.length)) {
      return null;
    }
    var first = Math.max(1, line - 1);
    var last = Math.min(lines.length, line + 1);
    var width = String(last).length;
    var out = [];
    for (var n = first; n <= last; ++n) {
      var failing = n === line;
      var text = lines[n - 1];
      var col = column;
      if (text.length > MAX_EXCERPT_LINE) {
        // Window around the column on the failing line, from the left
        // elsewhere: a logic property compiles to one long generated line.
        var start = failing ? Math.max(0, col - (MAX_EXCERPT_LINE >> 1)) : 0;
        var tail = text.length > start + MAX_EXCERPT_LINE ? "…" : "";
        text =
          (start > 0 ? "…" : "") + text.substr(start, MAX_EXCERPT_LINE) + tail;
        col = col - start + (start > 0 ? 1 : 0);
      }
      // The caret indent is derived from the gutter STRING, not a duplicated
      // width constant, so the two cannot drift apart.
      var gutter = (failing ? "  > " : "    ") + padStart(n, width) + " | ";
      out.push(gutter + text);
      if (failing && col >= 1) {
        out.push(repeat(" ", gutter.length + col - 1) + "^");
      }
    }
    return out.join("\n");
  };

  var describeError = function (err) {
    if (err && err.name && err.message) {
      return err.name + ": " + err.message;
    }
    return String((err && err.message) || err);
  };

  var MAX_FRAMES_ABOVE = 8;

  var logCodeError = function (label, phase, state, fn, err) {
    var scene = state && state.sceneId ? state.sceneId : "(unknown scene)";
    var heading = phase
      ? label + " — " + phase + ' of "' + scene + '"'
      : label + ' — "' + scene + '"';
    try {
      var frame = fn && fn.source ? findCodeFrame(err && err.stack) : null;
      var sourceLine = frame ? frame.line - BODY_LINE_OFFSET : 0;
      var body = frame ? excerpt(fn.source, sourceLine, frame.column) : null;
      if (body) {
        var parts = [heading, "  " + describeError(err)];
        // Frames ABOVE the block are where it actually broke (typically inside
        // the game lib, reached via G.*). Frames BELOW are always runActions →
        // _runActions → __changeScene → goToScene → choose → jQuery dispatch:
        // fixed, known, and the bulk of what made the old message unreadable.
        var above = frame.frames.slice(0, frame.frameIndex);
        for (var i = 0; i < above.length && i < MAX_FRAMES_ABOVE; ++i) {
          parts.push("    " + above[i]);
        }
        // "block source line" names the coordinate system rather than implying
        // a .dry file line — and stays honest for a logic property, whose
        // $code is compiler-GENERATED source, not what the author typed.
        parts.push(
          (above.length ? "  reached from block" : "  block") +
            " source line " +
            sourceLine +
            ", col " +
            frame.column +
            ":",
        );
        parts.push("");
        parts.push(body);
        console.error(parts.join("\n"));
        return;
      }
    } catch (ignored) {
      // Fall through to the flat message. This helper runs inside a catch
      // handler; it must never itself be the thing that throws.
    }
    var src =
      fn && fn.source
        ? String(fn.source).replace(/\s+/g, " ").trim().slice(0, 200)
        : "";
    console.error(
      heading +
        ": " +
        ((err && err.stack) || err) +
        (src ? "\n    source: " + src : ""),
    );
  };

  var runActions = function (actions, context, state, phase) {
    if (actions === undefined) {
      return;
    }
    each(actions, function (fn) {
      try {
        fn.call(context, state, state.qualities, context.gameLib);
      } catch (err) {
        logCodeError("Scene action error", phase, state, fn, err);
      }
    });
  };

  var runPredicate = function (predicate, default_, context, state) {
    var result = default_;
    if (predicate === undefined) {
      return result;
    }
    try {
      result = !!predicate.call(
        context,
        state,
        state.qualities,
        context.gameLib,
      );
    } catch (err) {
      // Swallowed (a bad predicate falls back to `default_`) but named — see
      // logCodeError. Predicates run often; a genuinely broken one repeats,
      // which is the point: it should be seen, not hidden.
      logCodeError("Scene predicate error", undefined, state, predicate, err);
    }
    return result;
  };

  var runExpression = function (expression, default_, context, state) {
    var result = default_;
    if (expression === undefined) {
      return result;
    }
    try {
      result = expression.call(
        context,
        state,
        state.qualities,
        context.gameLib,
      );
    } catch (err) {
      // Swallowed (falls back to `default_`) but named — see logCodeError.
      logCodeError("Scene expression error", undefined, state, expression, err);
    }
    return result;
  };

  var convertJSONToGame = function (json, callback) {
    var reviver = function (key, value) {
      if (isObject(value) && value.$code !== undefined) {
        return makeFunctionFromSource(value.$code);
      } else {
        return value;
      }
    };

    try {
      var game = JSON.parse(json, reviver);
      return callback(null, game);
    } catch (err) {
      return callback(err);
    }
  };

  var simpleContent = function (text) {
    return [{ type: "paragraph", content: text }];
  };

  var getCardinalNumber = function (value) {
    if (Math.floor(value) === value && value >= 0 && value <= 12) {
      // Integer, so use word.
      return [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
      ][value];
    } else {
      return value.toString();
    }
  };

  var getOrdinalNumber = function (value) {
    if (Math.floor(value) === value && value >= 0) {
      if (value <= 12) {
        return [
          "zeroth",
          "first",
          "second",
          "third",
          "fourth",
          "fifth",
          "sixth",
          "seventh",
          "eighth",
          "ninth",
          "tenth",
          "eleventh",
          "twelfth",
        ][value];
      } else {
        value = value.toString();
        if (/1[0-9]$/.test(value)) {
          return value + "th";
        } else {
          var last = value.substr(value.length - 1, 1);
          switch (last) {
            case "1":
              return value + "st";
            case "2":
              return value + "nd";
            case "3":
              return value + "rd";
            default:
              return value + "th";
          }
        }
      }
    } else {
      return value.toString();
    }
  };

  var getFudgeDisplay = function (value) {
    if (Math.floor(value) === value) {
      if (value > 3) {
        return "superb+" + (value - 3);
      } else if (value < -3) {
        return "terrible" + (value + 3);
      } else {
        switch (value) {
          case 3:
            return "superb";
          case 2:
            return "great";
          case 1:
            return "good";
          case 0:
            return "fair";
          case -1:
            return "mediocre";
          case -2:
            return "poor";
          case -3:
            return "terrible";
        }
      }
    } else {
      return value.toString();
    }
  };

  var getUserQDisplay = function (value, qdisplay) {
    for (var i = 0; i < qdisplay.content.length; ++i) {
      var case_ = qdisplay.content[i];
      var min = case_.min;
      var max = case_.max;
      if (
        (min === undefined || min <= value) &&
        (max === undefined || max >= value)
      ) {
        if (case_.output !== undefined) {
          return case_.output;
        } else {
          return value.toString();
        }
      }
    }
    return value.toString();
  };

  // broad difficulty from https://fallenlondon.wiki/wiki/Broad_difficulty

  var calculateBroadDifficulty = function (
    quality,
    difficulty,
    scaler,
    random,
  ) {
    if (!scaler) {
      scaler = 0.6;
    }
    if (scaler > 1) {
      scaler = scaler / 100;
    }
    var success_prob = scaler * (quality / difficulty);
    if (success_prob > 1) {
      success_prob = 1;
    }
    return success_prob;
  };

  // narrow difficulty from https://fallenlondon.wiki/wiki/Narrow_difficulty
  var calculateNarrowDifficulty = function (quality, difficulty, increment) {
    if (!increment) {
      increment = 0.1;
    }
    if (increment > 1) {
      increment = increment / 100;
    }
    var success_prob = (quality - difficulty) * increment + 0.5;
    if (success_prob > 1) {
      success_prob = 1;
    } else if (success_prob < increment) {
      success_prob = increment;
    }
    return success_prob;
  };

  // this function actually does the roll for success.
  var rollDifficulty = function (success_prob, random) {
    var rn;
    if (random) {
      rn = random.random();
    } else {
      rn = Math.random();
    }
    if (rn < success_prob) {
      return true;
    }
    return false;
  };

  // use the storynexus adjectives
  var displayDifficulty = function (success_prob) {
    if (success_prob <= 0.1) {
      return "almost impossible";
    } else if (success_prob <= 0.3) {
      return "high-risk";
    } else if (success_prob <= 0.4) {
      return "tough";
    } else if (success_prob <= 0.5) {
      return "very chancy";
    } else if (success_prob <= 0.6) {
      return "chancy";
    } else if (success_prob <= 0.7) {
      return "modest";
    } else if (success_prob <= 0.8) {
      return "very modest";
    } else if (success_prob <= 0.9) {
      return "low risk";
    } else {
      return "straightforward";
    }
  };

  // ------------------------------------------------------------------------

  // Objects with this interface are passed to a game state to have it
  // display content.
  var UserInterface = function () {};
  UserInterface.prototype.beginGame = function () {};
  UserInterface.prototype.displayContent = function (
    paragraphs,
    faceImage,
    faceImageOffset,
  ) {};
  // these are the dendrynexus display functions
  // displays the decks
  UserInterface.prototype.displayDecks = function (decks) {};
  // displays cards in hand
  UserInterface.prototype.displayHand = function (hand) {};
  // displays pinned cards (these are basically an alternate way of displaying choices)
  UserInterface.prototype.displayPinnedCards = function (cards) {};

  UserInterface.prototype.displayChoices = function (choices) {};
  UserInterface.prototype.displayGameOver = function () {
    this.displayContent(simpleContent("Game Over"));
  };
  UserInterface.prototype.removeChoices = function () {};
  // Called when the player makes a choice and new content is about to be
  // added (i.e. isn't called between output when the next scene is arrived
  // at via go-to).
  UserInterface.prototype.beginOutput = function () {};
  UserInterface.prototype.endOutput = function () {};
  UserInterface.prototype.newPage = function () {};
  UserInterface.prototype.setStyle = function (style) {};
  UserInterface.prototype.signal = function (data) {};
  UserInterface.prototype.setBg = function (img) {};
  UserInterface.prototype.setSprites = function (data) {};
  UserInterface.prototype.setSpriteStyle = function (loc, style) {};
  UserInterface.prototype.audio = function (audio) {};
  // Not part of the UI, but allows us to simply subclass.
  UserInterface.makeParentOf = function (OtherConstructor) {
    OtherConstructor.prototype = new UserInterface();
    OtherConstructor.constructor = OtherConstructor;
  };

  // ------------------------------------------------------------------------

  // An engine is given a user interface, the game and the current
  // game state (can be omitted). It is responsible for the logic of
  // the game.
  var DendryEngine = function (ui, game) {
    this.ui = ui;
    this.game = game;
    // The game's own code namespace, exposed to compiled content as `G`.
    // Empty (never undefined) so a UI that forgets setGameLib fails as
    // "G.engineTick is not a function" rather than a TypeError on undefined.
    this.gameLib = {};
    this._hasGameLib = false;
    this._qualityTargets = new WeakMap();
    this._installTextHelpers();
    this._warnedNoGameLib = false;
    // i18n: inert unless setLocale installs a catalog. No locale ⇒ English
    // ⇒ old UI unaffected.
    this.locale = null;
    this.catalog = null;
  };

  // Installs the game's own code (the sim, derivations — whatever `source/lib/`
  // exports). Same shape as setLocale: each UI hands the engine the game's
  // stuff, and NEITHER UI knows what is in it.
  DendryEngine.prototype.setGameLib = function (lib) {
    this.gameLib = Object.assign({}, lib || {});
    this._hasGameLib = Object.keys(lib || {}).length > 0;
    this._installTextHelpers();
    return this;
  };

  DendryEngine.prototype._presentation = function () {
    var saved = this.state.presentation;
    if (!saved || saved.version !== 1) {
      saved = this.state.presentation = {
        version: 1,
        qualities: {},
        currentContent: [],
        tempCurrentContent: [],
        title: null,
        outputs: null,
      };
    }
    saved.qualities = saved.qualities || {};
    saved.currentContent = saved.currentContent || [];
    saved.tempCurrentContent = saved.tempCurrentContent || [];
    return saved;
  };

  DendryEngine.prototype._installTextHelpers = function () {
    var that = this;
    var checkQ = function (Q) {
      if (!that.state || Q !== that.state.qualities)
        throw new Error(
          "Text helper received qualities from another engine/run.",
        );
    };
    var getText = function (Q, field) {
      checkQ(Q);
      var retained = that._presentation().qualities[field];
      if (
        retained &&
        retained.english === Q[field] &&
        !localization.validateRecipe(retained.recipe).length
      )
        return localization.clone(retained.recipe);
      if (retained) delete that._presentation().qualities[field];
      return localization.literal(Q[field]);
    };
    var setText = function (Q, field, keyOrRecipe, params) {
      checkQ(Q);
      var recipe =
        typeof keyOrRecipe === "string"
          ? localization.text(keyOrRecipe, params)
          : localization.clone(keyOrRecipe);
      var errors = localization.validateRecipe(recipe);
      if (errors.length) throw new Error(errors.join(" "));
      var english = localization.render(recipe, "en", null);
      Q[field] = english;
      if (Q[field] === english)
        that._presentation().qualities[field] = {
          english: english,
          recipe: recipe,
        };
      return Q[field];
    };
    Object.assign(this.gameLib, {
      nameText: localization.nameText,
      text: localization.text,
      literalText: localization.literal,
      rawText: localization.raw,
      markupText: localization.markup,
      joinText: localization.joinText,
      englishText: function (recipe) {
        return localization.render(recipe, "en", null);
      },
      setText: setText,
      getText: getText,
      copyText: function (Q, to, from) {
        checkQ(Q);
        var recipe = getText(Q, from);
        // Preserve unset/numeric sentinels used by existing history comparisons.
        var value = Q[from];
        Q[to] = value;
        if (recipe.kind !== "literal" && Q[to] === value)
          that._presentation().qualities[to] = {
            english: value,
            recipe: recipe,
          };
        return Q[to];
      },
      updateText: function (Q, field, patchOrMapper) {
        var recipe = getText(Q, field);
        if (typeof patchOrMapper === "function") recipe = patchOrMapper(recipe);
        else {
          if (recipe.kind !== "text")
            throw new Error("Parameter update requires a text recipe.");
          recipe.params = Object.assign(
            {},
            recipe.params,
            localization.clone(patchOrMapper || {}),
          );
        }
        return setText(Q, field, recipe);
      },
    });
  };

  DendryEngine.prototype._captureDisplayContent = function (content, useParas) {
    var that = this;
    var declarations = (this.game.data && this.game.data.localization) || {};
    return localization.captureContent(content, {
      useParas: useParas,
      nameBindings: declarations.nameBindings || {},
      grammarBindings: declarations.grammarBindings || {},
      captureContext: function (name) {
        return localization.clone(that.state.qualities[name]);
      },
      resolveDependency: function (def) {
        if (def.type !== "insert") return that._runPredicate(def.fn);
        var value = that._runExpression(def.fn);
        if (def.qdisplay) {
          value = that._getQDisplay(value, def.qdisplay);
          if (typeof value === "string") return localization.text(value);
          // Formatted qdisplay cases can be inline node arrays without any
          // stateDependencies. Capture their markup before ordinary JS-value
          // coercion below; Array.toString() would emit commas/[object Object].
          if (Array.isArray(value))
            return that._captureDisplayContent(value, false);
        } else if (def.quality) {
          var retained = that._presentation().qualities[def.quality];
          if (retained && retained.english === value)
            return that.gameLib.getText(that.state.qualities, def.quality);
          if (
            Array.isArray(declarations.displayQualities) &&
            declarations.displayQualities.indexOf(def.quality) !== -1 &&
            typeof value === "string"
          )
            return localization.text(value);
        }
        if (value && value.stateDependencies !== undefined) {
          return {
            kind: "content",
            nodes: that._captureDisplayContent(value, false).nodes,
          };
        }
        // Preserve Dendry's ordinary insert coercion for arrays and other
        // values; only explicitly retained display recipes are structured.
        return value && typeof value === "object"
          ? localization.literal(value.toString())
          : typeof value === "string"
            ? localization.literal(value)
            : localization.clone(value);
      },
    });
  };

  DendryEngine.prototype._renderSnapshot = function (snapshot, english) {
    return localization.renderContent(
      snapshot,
      english ? "en" : this.locale,
      english ? null : this.catalog,
    );
  };
  DendryEngine.prototype.renderContent = function (content, useParas) {
    return this._renderSnapshot(
      this._captureDisplayContent(content, useParas !== false),
    );
  };
  DendryEngine.prototype.renderLine = function (content) {
    return contentHTML.convertLine(this.renderContent(content, false));
  };
  DendryEngine.prototype.getSceneTitle = function (sceneId) {
    sceneId = sceneId || this.state.sceneId;
    var presentation = this._presentation();
    if (sceneId === this.state.sceneId && presentation.title)
      return contentHTML.convertLine(this._renderSnapshot(presentation.title));
    var scene = this.game.scenes[sceneId];
    return scene ? this.renderLine(scene.title || sceneId) : sceneId;
  };
  DendryEngine.prototype.getCurrentTitle = function () {
    return this.getSceneTitle();
  };

  DendryEngine.prototype._renderRecord = function (record) {
    var rendered = Object.assign({}, record);
    if (record.presentation) {
      if (record.presentation.title)
        rendered.title = this._renderSnapshot(record.presentation.title);
      if (record.presentation.subtitle)
        rendered.subtitle = this._renderSnapshot(record.presentation.subtitle);
    }
    return rendered;
  };
  DendryEngine.prototype._renderRecords = function (records) {
    var that = this;
    return (records || []).map(function (record) {
      return that._renderRecord(record);
    });
  };
  DendryEngine.prototype.renderChoices = function (records) {
    return this._renderRecords(records);
  };
  DendryEngine.prototype._renderPage = function () {
    var that = this;
    var segments = this._presentation().currentContent;
    if (!segments.length) return this.state.currentContent || [];
    return segments.reduce(function (result, segment) {
      return result.concat(that._renderSnapshot(segment));
    }, []);
  };
  DendryEngine.prototype.refreshPresentation = function () {
    if (!this.state || !this.state.sceneId) return this;
    var media = this.state.currentContentFaceImage;
    this.ui.newPage();
    this.ui.removeChoices();
    this.ui.displayContent(
      this._renderPage(),
      media ? media.image : undefined,
      media ? media.offset : undefined,
    );
    var outputs = this._presentation().outputs;
    if (outputs) {
      if (outputs.choices)
        this.ui.displayChoices(this._renderRecords(outputs.choices));
      if (outputs.decks)
        this.ui.displayDecks(this._renderRecords(outputs.decks));
      if (outputs.hand)
        this.ui.displayHand(
          this._renderRecords(outputs.hand),
          outputs.maxCards,
        );
      if (outputs.pinned)
        this.ui.displayPinnedCards(this._renderRecords(outputs.pinned));
    }
    this.ui.setBg(this.state.bg);
    this.ui.setSprites(this.state.sprites);
    return this;
  };

  // Installs a runtime translation overlay. `catalog` maps an English
  // source string (the key) to its translation. Passing null clears it.
  DendryEngine.prototype.setLocale = function (locale, catalog, names) {
    this.locale = locale || null;
    this.catalog = names
      ? localization.mergeNames(catalog, names)
      : catalog || null;
    return this;
  };

  // Public catalog lookup for strings that are NOT content nodes — e.g. row
  // labels built by the game's own lib (source/lib/brief.js), which never pass
  // through _localizePlain because they were never in a content tree. Same
  // English-as-key contract as the content catalog. Identity when no catalog is
  // installed, which is what keeps the old shell (locale === null) English.
  DendryEngine.prototype.translate = function (s, params) {
    if (typeof s !== "string") {
      return s;
    }
    if (params !== undefined)
      return localization.render(
        localization.text(s, params),
        this.locale,
        this.catalog,
      );
    if (!this.catalog) return s;
    return localization.render(localization.text(s), this.locale, this.catalog);
  };

  // Public wrapper for _getQDisplay: lets a derived view-model (e.g.
  // source/lib/brief.js's row builders) carry a raw quality VALUE plus the
  // NAME of the qdisplay that classifies it, instead of pre-computing the
  // band itself. brief.js only ever gets `Q` — it cannot reach `this.game`,
  // so it cannot read source/qdisplays/*.dry directly — but it can name one.
  // That keeps every threshold written in exactly one place (the qdisplay
  // file) instead of being duplicated into JS wherever a row needs a band.
  DendryEngine.prototype.qdisplay = function (value, qDisplayId) {
    // Use the same capture/render path as authored inserts. Keep _getQDisplay
    // locale-independent: it also supplies captured pages and English fallback.
    return this.renderLine(this._getQDisplay(value, qDisplayId));
  };

  DendryEngine.prototype.displayGameOver = function () {
    this.ui.displayGameOver();
    return this;
  };

  DendryEngine.prototype._resolveImage = function (image) {
    if (!image || !image.branches) return image;
    for (var branch of image.branches) {
      if (!branch.predicate || this._runPredicate(branch.predicate))
        return branch.value;
    }
  };

  DendryEngine.prototype.displayChoices = function () {
    // TODO: dendrynexus - if the current scene is a hand, display the decks, hand, and pinned cards.
    var choices = this.getCurrentChoices();
    assert(choices);
    var scene = this.getCurrentScene();
    var outputs = (this._presentation().outputs = {});
    if (scene.isHand) {
      // separate choices into decks and pinned cards
      var decks = [];
      var pinnedCards = [];
      for (var c of choices) {
        var choiceScene = this.game.scenes[c.id];
        if (choiceScene.isDeck) {
          // if the deck has
          if (!this._drawFromDeck(c.id)) {
            c.canChoose = false;
            c.subtitle =
              c.unavailableSubtitle || "No cards available from deck.";
          } else {
            c.canChoose = true;
          }
          c.isDeck = true;
          c.image = this._resolveImage(choiceScene.cardImage);
          decks.push(c);
        } else if (choiceScene.isPinnedCard) {
          c.isDeck = false;
          c.image = this._resolveImage(choiceScene.cardImage);
          pinnedCards.push(c);
        }
      }
      if (!this.state.currentHands[this.state.sceneId]) {
        this.state.currentHands[this.state.sceneId] = [];
      }
      var currentHand = this.state.currentHands[this.state.sceneId];
      // TODO: check the viewIf/chooseIf conditions for all cards in the current hand, and filter them if they no longer work...
      var handIds = {};
      for (var card of currentHand) {
        handIds[card.id] = card;
      }
      handIds = this.__filterViewable(handIds);
      for (var i = 0; i < currentHand.length; i++) {
        while (currentHand[i] && !handIds[currentHand[i].id]) {
          currentHand.splice(i, 1);
        }
      }
      outputs.decks = localization.clone(decks);
      outputs.hand = localization.clone(currentHand);
      outputs.pinned = localization.clone(pinnedCards);
      outputs.maxCards = scene.maxCards;
      this.ui.displayDecks(this._renderRecords(decks));
      this.ui.displayHand(this._renderRecords(currentHand), scene.maxCards);
      this.ui.displayPinnedCards(this._renderRecords(pinnedCards));
    } else {
      if (this.state.enableTranscript) {
        this.transcript.push(choices);
      }
      outputs.choices = localization.clone(choices);
      this.ui.displayChoices(this._renderRecords(choices));
    }
    return this;
  };

  DendryEngine.prototype.displaySceneContent = function (restorePage) {
    var scene = this.getCurrentScene();
    assert(scene);
    var sceneSignal = scene.signal || this.game.sceneSignal;
    var presentation = this._presentation();
    if (sceneSignal !== undefined) {
      this.ui.signal({
        signal: sceneSignal,
        event: "scene-display",
        id: this.state.sceneId,
      });
    }
    if (restorePage) {
      this.ui.newPage();
      this.state.currentContent = this.state.tempCurrentContent.slice();
      presentation.currentContent = localization.clone(
        presentation.tempCurrentContent,
      );
      presentation.title = localization.clone(presentation.tempTitle || null);
      this.state.currentContentFaceImage =
        this.state.tempCurrentContentFaceImage || null;
      var restoredImage = this.state.currentContentFaceImage;
      this.ui.displayContent(
        this._renderPage(),
        restoredImage ? restoredImage.image : undefined,
        restoredImage ? restoredImage.offset : undefined,
      );
    } else if (scene.newPage) {
      this.ui.newPage();
      this.state.currentContent = [];
      presentation.currentContent = [];
      this.state.currentContentFaceImage = null;
    }
    this.ui.setStyle(scene.style);
    this.ui.removeChoices();

    if (scene.content !== undefined && !restorePage) {
      var snapshot = this._captureDisplayContent(scene.content, true);
      var displayContent = this._renderSnapshot(snapshot, true);
      // A recipe-less old page may be continued. Capture its stored fallback
      // as literal nodes before appending newly authored recipe segments.
      if (
        !presentation.currentContent.length &&
        this.state.currentContent.length
      ) {
        presentation.currentContent.push({
          kind: "content",
          nodes: this.state.currentContent.map(function (node) {
            var old = Object.assign({}, node);
            if (old.content !== undefined)
              old.content = localization.raw(
                contentHTML.convertLine(old.content),
              );
            return old;
          }),
        });
      }
      presentation.currentContent.push(snapshot);
      var faceImage = this._resolveImage(scene.faceImage);
      if (faceImage) {
        this.state.currentContentFaceImage = {
          image: faceImage,
          offset: this.state.currentContent.length,
        };
      }
      if (this.state.enableTranscript) {
        this.transcript = this.transcript.concat(displayContent);
      }
      this.state.currentContent =
        this.state.currentContent.concat(displayContent);
      this.ui.displayContent(this._renderSnapshot(snapshot), faceImage);
    }
    if (!restorePage || !presentation.title)
      presentation.title = this._captureDisplayContent(
        scene.title || scene.id,
        false,
      );
    this._runActions(scene.onDisplay, "on-display");

    return this;
  };

  DendryEngine.prototype.choose = function (choiceIndex) {
    var choices = this.choiceCache;

    // Check for valid choice.
    assert(choices);
    if (choices.length <= choiceIndex) {
      throw new Error(
        "No choice at index " +
          choiceIndex +
          ", only " +
          choices.length +
          " choices are available.",
      );
    }

    // Commit the choice.
    var choice = choices[choiceIndex];
    if (!choice.canChoose) {
      throw new Error(
        "Attempted to choose index " +
          choiceIndex +
          ", but " +
          "that choice is unavailable.",
      );
    }

    var id = choice.id;
    if (this.state.enableTranscript) {
      this.transcript.push("> " + choice.title);
    }

    delete this.choiceCache;
    this.goToScene(id);

    return this;
  };

  DendryEngine.prototype.chooseSceneId = function (sceneId) {
    delete this.choiceCache;
    this.goToScene(id);

    return this;
  };

  // TODO: dendrynexus - draw card
  DendryEngine.prototype.drawCard = function (deckId) {
    var currentSceneId = this.state.sceneId;
    var scene = this.getCurrentScene();
    assert(scene);

    var currentHand = this.state.currentHands[currentSceneId];
    // return a message saying that there are too many cards
    if (scene.maxCards <= currentHand.length) {
      return { id: null, title: "no_space_in_hand" };
    }
    // get an available card from deckId
    // card is {id: id, title: title}
    var card = this._drawFromDeck(deckId);
    // distinguish between the "no space left in hand" and "no card in deck" situations?
    if (!card) {
      return { id: null, title: "no_card_in_deck" };
    }
    this.state.lastDrawnCard = card;
    card.image = this._resolveImage(this.game.scenes[card.id].cardImage);
    this.state.currentHands[currentSceneId].push(card);

    // display the hand
    this.ui.displayHand(
      this._renderRecords(this.state.currentHands[currentSceneId]),
      scene.maxCards,
    );
    var outputs =
      this._presentation().outputs || (this._presentation().outputs = {});
    outputs.hand = localization.clone(this.state.currentHands[currentSceneId]);
    outputs.maxCards = scene.maxCards;
    return this._renderRecord(card);
  };

  // dendrynexus - play a card (remove it from the current hand)
  // should this be the code for pinned cards as well?
  DendryEngine.prototype.playCard = function (cardId) {
    var currentSceneId = this.state.sceneId;
    var currentHand = this.state.currentHands[currentSceneId];
    // remove card from hand
    for (var i = 0; i < currentHand.length; i++) {
      if (currentHand[i].id == cardId) {
        currentHand.splice(i, 1);
        break;
      }
    }
    this.state.lastPlayedCard = this.game.scenes[cardId];
    // Shallow snapshot of Q taken BEFORE the card's on-arrival runs, so a
    // later "return card to hand" (content: easy_discard) can revert whatever
    // cooldown timer the card set — by *_timer key, independent of how the
    // card names it. Generic mechanism, like lastPlayedCard itself; the engine
    // attaches no meaning to it.
    this.state.lastPlayedCardQ = Object.assign({}, this.state.qualities);
    delete this.choiceCache;
    this.goToScene(cardId);
  };

  DendryEngine.prototype.playPinnedCard = function (cardId) {
    delete this.choiceCache;
    this.goToScene(cardId);
  };

  DendryEngine.prototype.goToScene = function (id) {
    this.state.sceneIdsSinceGoTo = [];
    this.ui.beginOutput();
    this.__changeScene(id);
    this.ui.endOutput();
  };

  DendryEngine.prototype.beginGame = function (rndSeeds) {
    // A UI that forgets setGameLib reproduces the exact bug this API exists to
    // kill: content's calls into the game lib throw, runActions SWALLOWS the
    // throw, and the game plays on over a dead simulation. The audit guard
    // cannot catch this (it is a UI omission, not a content one), so say it out
    // loud, once.
    if (!this._warnedNoGameLib && !this._hasGameLib) {
      this._warnedNoGameLib = true;
      console.warn(
        "dendrynexus: no game lib installed (engine.setGameLib was never called). " +
          "Any content calling G.* will throw into a swallowed catch and the " +
          "game will look fine while nothing runs.",
      );
    }
    var previousState = this.state;
    this.random = rndSeeds ? Random.fromSeeds(rndSeeds) : Random.fromUnique();
    this.state = {
      sceneId: null,
      sceneIdsSinceGoTo: [],
      rootSceneId: this.game.rootScene || this.game.firstScene || "root",
      gameOver: false,
      visits: {},
      qualities: {},
      currentRandomState: null,
      currentContent: [],
      currentContentFaceImage: null,
      // tempCurrentContent is used for when the
      // player visits the stats or settings pages in order to remember
      // where the previous page was?
      tempCurrentContent: [],
      tempCurrentContentFaceImage: null,
      // Translation recipes are presentation data. Q/currentContent/hands
      // always retain the ordinary English values consumed by game logic.
      presentation: {
        version: 1,
        qualities: {},
        currentContent: [],
        tempCurrentContent: [],
        title: null,
        outputs: null,
      },
      // prevSpecialSceneId is only set when visiting scene tagged with
      // isSpecial = true, and is the scene before the special scene.
      prevSpecialSceneId: null,
      prevSceneId: null,
      // every time a top-level scene changes,
      // this record the last-visited qualified id within that scene.
      prevTopSceneId: null,
      // jumpScene is defined within a scene file, indicating the scene that
      // @jumpScene will go to. Basically it's used to make subroutines.
      jumpSceneId: null,
      // achievements is a dict of all the current achievements.
      // persist achievements in the browser through localstorage?
      achievements: {},
      achievementsEligible: true,
      // current background image
      bg: null,
      // sceneStack is used for goSub
      sceneStack: [],
      // true if just popped out of a returnScene
      justReturned: false,
      // just returned from a goSubStart
      justReturnedStart: false,
      // just returned from a goSubEnd
      justReturnedEnd: false,
      // sprites is a mapping from location to file
      sprites: {},
      // dendrynexus stuff
      // mapping from sceneId to list of sceneIds - indicating the current hand in each of those scenes.
      currentHands: {},
      // last drawn card
      lastDrawnCard: null,
      lastPlayedCard: null,
      // Q snapshot at the moment lastPlayedCard was played (see playCard).
      lastPlayedCardQ: null,

      enableTranscript: false,
      // whether or not to disable saves
      disableSaves: false,
    };
    // TODO: transcript
    this.transcript = [];

    this._setUpQualities();
    this._loadAchievements();

    this.ui.beginGame();

    var id = this.game.firstScene || this.state.rootSceneId;
    this.goToScene(id);
    if (previousState && previousState.bg && !this.state.bg)
      this.ui.setBg(null);
    if (
      previousState &&
      previousState.sprites &&
      !Object.keys(this.state.sprites).length
    ) {
      this.ui.setSprites(this.state.sprites);
    }

    return this;
  };

  DendryEngine.prototype._loadAchievements = function () {
    // Global unlocks belong to this browser, not to the imported save's
    // author. Rebuild them even when no local ledger exists. Keep the
    // game_achievement_* qualities as the restored playthrough's record.
    this.state.achievements = {};
    for (var quality in this.state.qualities) {
      if (quality.indexOf("achievement_") === 0) {
        delete this.state.qualities[quality];
      }
    }
    if (typeof localStorage !== "undefined") {
      var key = this._achievementStorageKey();
      if (key && localStorage[key]) {
        this.state.achievements = JSON.parse(localStorage[key]);
        // add a special quality named 'achievement_'
        for (var achievement in this.state.achievements) {
          this.state.qualities["achievement_" + achievement] = 1;
        }
      }
    }
  };

  DendryEngine.prototype._achievementStorageKey = function () {
    var ifid = (this.game.info && this.game.info.ifid) || this.game.ifid;
    return ifid ? storageNamespace(ifid) + ":achievements" : null;
  };

  DendryEngine.prototype.gameOver = function () {
    this.state.gameOver = true;
    this.displayGameOver();
    return this;
  };

  DendryEngine.prototype.isGameOver = function () {
    return this.state.gameOver;
  };

  DendryEngine.prototype.getCurrentScene = function () {
    var scene = this.game.scenes[this.state.sceneId];
    assert(scene !== undefined);
    return scene;
  };

  // Returns the choices for the current scene. Choices are objects
  // with an id and a title property, not to be confused with the
  // option objects in a scene (though options are used to generate
  // choices). Choices are compiled from the options belonging to the
  // current scene.
  DendryEngine.prototype.getCurrentChoices = function () {
    return this.choiceCache;
  };

  // Sets the current state of the engine from an exportable state.
  // Saves keep resolved image paths (hand cards, page portraits, sprites,
  // qualities). When an asset is re-encoded under a new extension (e.g.
  // x.jpg -> x.webp), a stored path the game no longer authors is replaced by
  // the single authored path sharing its stem. Anything else is left alone.
  var IMAGE_PATH = /\.(?:webp|jpe?g|png|gif|svg|avif)$/i;
  function imageStem(path) {
    return path.replace(IMAGE_PATH, "");
  }
  DendryEngine.prototype._authoredImages = function () {
    if (this.__authoredImages) return this.__authoredImages;
    var known = new Set();
    var byStem = new Map();
    (function walk(value) {
      if (typeof value === "string") {
        if (IMAGE_PATH.test(value) && !known.has(value)) {
          known.add(value);
          var stem = imageStem(value);
          byStem.set(stem, byStem.has(stem) ? null : value);
        }
      } else if (Array.isArray(value)) {
        value.forEach(walk);
      } else if (value && typeof value === "object") {
        for (var key in value)
          if (Object.prototype.hasOwnProperty.call(value, key))
            walk(value[key]);
      }
    })(this.game.scenes);
    return (this.__authoredImages = { known: known, byStem: byStem });
  };
  DendryEngine.prototype._migrateImagePaths = function (value) {
    var images = this._authoredImages();
    return (function migrate(v) {
      if (typeof v === "string") {
        if (!IMAGE_PATH.test(v) || images.known.has(v)) return v;
        return images.byStem.get(imageStem(v)) || v;
      }
      if (Array.isArray(v)) {
        for (var i = 0; i < v.length; i++) v[i] = migrate(v[i]);
      } else if (v && typeof v === "object") {
        for (var key in v)
          if (Object.prototype.hasOwnProperty.call(v, key))
            v[key] = migrate(v[key]);
      }
      return v;
    })(value);
  };

  DendryEngine.prototype.setState = function (state) {
    // Set the state.
    this.state = this._migrateImagePaths(state);
    this._setUpQualities();
    this.random = Random.fromState(this.state.currentRandomState);
    this._loadAchievements();

    var scene = this.getCurrentScene();
    // On load, re-render content and re-run onDisplay, mirroring normal
    // scene entry (displaySceneContent shows content, THEN runs onDisplay,
    // THEN choices are compiled). onArrival is deliberately NOT re-run.
    // Ordering matters two ways:
    //  1. displayContent MUST run before onDisplay: onDisplay actions may
    //     include display-time view code (e.g. d3 drawing into an <svg>
    //     that the scene's own content emits), which needs those content
    //     elements present in the DOM — exactly as on normal entry.
    //  2. onDisplay MUST run before _compileChoices: it can mutate
    //     qualities a choice's view-if/choose-if depends on, so choices
    //     must be compiled against post-onDisplay state.
    this.ui.newPage();
    this.ui.removeChoices();
    // Saves predating page portraits can recover a static scene image.
    if (
      this.state.currentContentFaceImage === undefined &&
      typeof scene.faceImage === "string"
    ) {
      this.state.currentContentFaceImage = {
        image: scene.faceImage,
        offset: 0,
      };
    }
    var restoredFaceImage = this.state.currentContentFaceImage;
    this.ui.displayContent(
      this._renderPage(),
      restoredFaceImage ? restoredFaceImage.image : undefined,
      restoredFaceImage ? restoredFaceImage.offset : undefined,
    );
    if (this.isGameOver()) {
      this.displayGameOver();
    } else {
      this._runActions(scene.onDisplay, "on-display");
      this.choiceCache = this._compileChoices(scene);
      this.displayChoices();
    }
    this.ui.setSprites(this.state.sprites);
    this.ui.setBg(this.state.bg);
    return this;
  };

  // Returns a data structure for exporting without any accessors or
  // complex classes.
  DendryEngine.prototype.getExportableState = function () {
    // Because we only have complex state in the qualities (they have
    // accessors), and because we save with JSON (which calls
    // accessors correctly), we don't have to worry about giving the
    // actual state. Note that, if you want to keep this object, however,
    // you want to clone it somehow (turning it to and from json,
    // for example), otherwise it will change as the engine updates.
    return this.state;
  };

  // ------------------------------------------------------------------------

  DendryEngine.prototype._getQDisplay = function (value, qDisplayId) {
    switch (qDisplayId) {
      case "cardinal":
      case "number":
        return getCardinalNumber(value);
      case "ordinal":
        return getOrdinalNumber(value);
      case "fudge":
        return getFudgeDisplay(value);
      default:
        var qdisplay = this.game.qdisplays[qDisplayId];
        assert(qdisplay !== undefined);
        return getUserQDisplay(value, qdisplay);
    }
  };

  DendryEngine.prototype._evaluateStateDependencies = function (defs) {
    var result = [];

    for (var i = 0; i < defs.length; ++i) {
      var value;
      var def = defs[i];
      var fn = def.fn;
      switch (def.type) {
        case "insert":
          value = this._runExpression(fn);
          if (def.qdisplay) {
            value = this._getQDisplay(value, def.qdisplay);
          } else {
            value = value.toString();
          }
          break;

        default:
          assert(def.type === "predicate");
          value = this._runPredicate(fn);
          break;
      }

      // Recurse the resolution into the resulting value, if needed.
      if (value.stateDependencies !== undefined) {
        // We have to resolve the nested state dependencies.
        value = this._makeDisplayContent(value, false);
      }
      result.push(value);
    }
    return result;
  };

  DendryEngine.prototype._mergeStateEvalsInArray = function (array, evals) {
    if (!Array.isArray(array)) {
      array = [array];
    }
    var result = [];
    for (var i = 0; i < array.length; ++i) {
      result = result.concat(this._mergeStateEvals(array[i], evals));
    }
    return result;
  };

  DendryEngine.prototype._mergeStateEvals = function (content, evals) {
    if (content.type === undefined) {
      return [content];
    }

    var result;
    switch (content.type) {
      case "conditional":
        if (evals[content.predicate]) {
          result = this._mergeStateEvalsInArray(content.content, evals);
        } else {
          result = [];
        }
        break;
      case "insert":
        result = evals[content.insert];
        break;
      default:
        var newE = { type: content.type };
        newE.content = this._mergeStateEvalsInArray(content.content, evals);
        result = [newE];
        break;
    }
    return result;
  };

  // Look up a single source string in the active catalog. Identity if the
  // key is absent or no catalog is active.
  DendryEngine.prototype._localizeString = function (s) {
    var t = this.catalog[s];
    return typeof t === "string" ? t : s;
  };

  // Localize ONLY a whole single-plain-string content value (a bare string,
  // or a one-element array whose element is a string). Everything structural
  // — multi-fragment runs, typed nodes, and anything carrying inserts/
  // conditionals — is passed through unchanged, deferred to the later
  // placeholder/per-clause transform (dendrynexus_ten_plan.md §6). Zero
  // overhead and zero copying when no catalog is active. Placed here, BEFORE
  // _mergeStateEvals flattens inserts/conditionals, so the deferred transform
  // slots in without relocating this seam.
  DendryEngine.prototype._localizePlain = function (v) {
    if (!this.catalog) {
      return v;
    }
    if (typeof v === "string") {
      return this._localizeString(v);
    }
    if (Array.isArray(v) && v.length === 1 && typeof v[0] === "string") {
      return [this._localizeString(v[0])];
    }
    return v;
  };

  DendryEngine.prototype._makeDisplayContent = function (content, useParas) {
    // Legacy callers pass useParas=true even for compiled inline titles.
    // Historically a content wrapper without paragraph nodes stayed inline.
    var inline = Array.isArray(content);
    if (
      content &&
      typeof content === "object" &&
      !content.type &&
      content.content !== undefined
    ) {
      var nodes = Array.isArray(content.content)
        ? content.content
        : [content.content];
      inline = !nodes.some(function (node) {
        return (
          node &&
          ["paragraph", "heading", "quotation", "attribution", "hrule"].indexOf(
            node.type,
          ) !== -1
        );
      });
    }
    return this.renderContent(content, inline ? false : useParas);
  };

  DendryEngine.prototype._setUpQualities = function () {
    var _Q = (this._qualitiesAccessorsPrivate = {});
    var Q =
      this._qualityTargets.get(this.state.qualities) || this.state.qualities;
    var that = this;
    var presentation = this._presentation();
    var proxy = new Proxy(Q, {
      set: function (target, key, value) {
        // Reflect against the target avoids a second defineProperty trap for
        // one assignment, while retaining the established quality setters.
        delete presentation.qualities[key];
        return Reflect.set(target, key, value, target);
      },
      deleteProperty: function (target, key) {
        delete presentation.qualities[key];
        return Reflect.deleteProperty(target, key);
      },
      defineProperty: function (target, key, descriptor) {
        delete presentation.qualities[key];
        return Reflect.defineProperty(target, key, descriptor);
      },
    });
    this._qualityTargets.set(proxy, Q);
    this.state.qualities = proxy;
    objEach(this.game.qualities, function (id, quality) {
      var min = quality.min;
      var max = quality.max;
      var signal = quality.signal || that.game.qualitySignal;
      var predicate = quality.isValid;
      var needsAccessors =
        min !== undefined ||
        max !== undefined ||
        signal !== undefined ||
        predicate !== undefined;
      if (needsAccessors) {
        if (Q[id] !== undefined) {
          _Q[id] = Q[id];
        }
        Q.__defineGetter__(id, function () {
          return _Q[id];
        });
        Q.__defineSetter__(id, function (value) {
          if (min !== undefined && value < min) {
            value = min;
          }
          if (max !== undefined && value > max) {
            value = max;
          }
          var was = _Q[id];
          _Q[id] = value;

          // Check if the new value is not allowed.
          if (!that._runPredicate(predicate, true)) {
            // Reverse the change.
            _Q[id] = value = was;
          }

          // Signal after the change is made.
          if (signal !== undefined && value !== was) {
            var signalObj = {
              signal: signal,
              event: "quality-change",
              id: id,
              now: value,
            };
            if (was !== undefined) {
              signalObj.was = was;
            }
            that.ui.signal(signalObj);
          }
        });
      }
      if (quality.initial !== undefined && Q[id] === undefined) {
        Q[id] = quality.initial;
      }
    });
  };

  DendryEngine.prototype._runActions = function (actions, phase) {
    runActions(actions, this, this.state, phase);
  };

  DendryEngine.prototype._runPredicate = function (predicate, default_) {
    return runPredicate(predicate, default_, this, this.state);
  };

  DendryEngine.prototype._runExpression = function (expression, default_) {
    return runExpression(expression, default_, this, this.state);
  };

  DendryEngine.prototype.__changeScene = function (id) {
    if (this.state.justReturned) {
      this.state.justReturned = false;
    }
    var scene = null;
    var restorePage = false;
    // if id is 'prevScene', go to the previous scene.
    if (id == "prevScene") {
      if (this.prevSceneId === null) {
        // this really only comes up on the very first scene of the game.
      }
      scene = this.game.scenes[this.state.prevSceneId];
      id = this.state.prevSceneId;
      assert(scene);
    } else if (id == "prevTopScene") {
      scene = this.game.scenes[this.state.prevTopSceneId];
      id = this.state.prevTopSceneId;
      assert(scene);
    } else if (id == "jumpScene") {
      scene = this.game.scenes[this.state.jumpSceneId];
      id = this.state.jumpSceneId;
      assert(scene);
    } else if (id === "backSpecialScene") {
      scene = this.game.scenes[this.state.prevSpecialSceneId];
      id = this.state.prevSpecialSceneId;
      restorePage = true;
      assert(scene);
      // if prevSpecialSceneId is null, this indicates that
      // we're not within a specialScene, and we can set a jump point.
      this.state.prevSpecialSceneId = null;
    } else {
      scene = this.game.scenes[id];
      assert(scene);
    }

    // Leave previous scene.
    var fromId = this.state.sceneId;
    var lastScene = this.game.scenes[fromId];
    if (!!fromId) {
      this.state.prevSceneId = fromId;
      if (lastScene.newPage) {
        this.state.prevTopSceneId = fromId;
      }
      if (scene.isSpecial && this.state.prevSpecialSceneId === null) {
        this.state.tempCurrentContent = this.state.currentContent.slice();
        this.state.tempSceneMedia = {
          bg: this.state.bg,
          sprites: this.state.sprites,
        };
        this.state.tempCurrentContentFaceImage =
          this.state.currentContentFaceImage || null;
        this._presentation().tempCurrentContent = localization.clone(
          this._presentation().currentContent,
        );
        this._presentation().tempTitle = localization.clone(
          this._presentation().title,
        );
        this.state.prevSpecialSceneId = fromId;
      }
      var from = this.getCurrentScene();
      this._runActions(from.onDeparture, "on-departure");
      var fromSignal = from.signal || this.game.sceneSignal;
      if (fromSignal !== undefined) {
        this.ui.signal({
          signal: fromSignal,
          event: "scene-departure",
          id: this.state.sceneId,
          to: id,
        });
      }
    }

    // Arrive at current scene.
    this.state.sceneId = id;
    this.state.sceneIdsSinceGoTo.push(id);

    if (scene.setRoot) {
      this.state.rootSceneId = id;
    }
    if (scene.setJump) {
      this.state.jumpSceneId = scene.setJump;
    }

    if (scene.countVisitsMax !== undefined) {
      if (this.state.visits[id] === undefined) {
        this.state.visits[id] = 1;
      } else if (this.state.visits[id] < scene.countVisitsMax) {
        this.state.visits[id]++;
      }
    }

    if (!restorePage && !this.state.justReturned) {
      // If we go back from a special scene (e.g. the stats page),
      // we probably don't want to run the scene actions again.
      this._runActions(scene.onArrival, "on-arrival");
      // TODO: After running onArrival, we should run call if call has
      if (scene.call) {
        var callScene = this.game.scenes[scene.call];
        this._runActions(callScene.onArrival, "on-arrival (call)");
      }
    }
    var sceneSignal = scene.signal || this.game.sceneSignal;
    if (sceneSignal !== undefined) {
      var signal = {
        signal: sceneSignal,
        event: "scene-arrival",
        id: id,
      };
      if (!!fromId) {
        signal.from = fromId;
      }
      this.ui.signal(signal);
    }

    // We're done with any code that might generate random numbers
    // (except go-to, which will recurse into this method anyway), so we
    // can store the seed which can be used to replay the behavior
    // from here.
    this.state.currentRandomState = this.random.getState();
    //if (!this.state.justReturned) {
    // if the state has just returned from a goSub, we don't display
    // the content?
    // TODO: i'm not sure what the best logic for this is...
    // Maybe the text pre-gosub should be displayed only after the goSub?
    this.displaySceneContent(restorePage);
    //}
    // display background
    var restoredMedia = restorePage && this.state.tempSceneMedia;
    var bg = restoredMedia ? restoredMedia.bg : this._resolveImage(scene.setBg);
    if (bg || restoredMedia) {
      this.state.bg = bg;
      this.ui.setBg(bg);
    }
    var sprites = restoredMedia
      ? restoredMedia.sprites
      : this._resolveImage(scene.setSprites);
    if (sprites || restoredMedia) {
      // A conditional branch selects a complete layout. A legacy list updates
      // individual positions, including a per-position "none" to remove one.
      if (!restoredMedia && Array.isArray(sprites)) {
        var layout = new Map();
        var previous = this.state.sprites;
        if (
          !scene.setSprites.branches &&
          previous &&
          typeof previous === "object"
        ) {
          var entries = Array.isArray(previous)
            ? previous
            : Object.entries(previous);
          for (var entry of entries) layout.set(entry[0].toLowerCase(), entry);
        }
        for (var [loc, image] of sprites) {
          if (image === "none" || image === "clear")
            layout.delete(loc.toLowerCase());
          else layout.set(loc.toLowerCase(), [loc, image]);
        }
        sprites = Array.from(layout.values());
      }
      this.state.sprites = sprites;
      this.ui.setSprites(sprites);
    }
    if (restoredMedia) delete this.state.tempSceneMedia;
    if (scene.audio) {
      this.ui.audio(scene.audio);
    }
    // TODO: there has got to be a better way of doing this.
    if (scene.setTopLeftStyle) {
      this.ui.setSpriteStyle("topLeft", scene.setTopLeftStyle);
    }
    if (scene.setTopRightStyle) {
      this.ui.setSpriteStyle("topRight", scene.setTopRightStyle);
    }
    if (scene.setBottomLeftStyle) {
      this.ui.setSpriteStyle("bottomLeft", scene.setBottomLeftStyle);
    }
    if (scene.setBottomRightStyle) {
      this.ui.setSpriteStyle("bottomRight", scene.setBottomRightStyle);
    }
    // update achievement
    if (scene.achievement) {
      this.achieve(scene.achievement);
    }

    // Check if we have any reason to leave the scene, or end the game.
    var done = false;
    if (scene.gameOver === true) {
      done = true;
      this.gameOver();
    } else if (scene.goSubEnd && !this.state.justReturnedEnd) {
      // goSub
      var validSubs = [];
      for (var s1 = 0; s1 < scene.goSub.length; ++s1) {
        var sub = scene.goSub[s1];
        if (sub.predicate === undefined || this._runPredicate(sub.predicate)) {
          validSubs.push(sub.id);
        }
      }
    } else if (scene.goTo) {
      // Find all valid gotos.
      var validGoToIds = [];
      for (var i = 0; i < scene.goTo.length; ++i) {
        var goTo = scene.goTo[i];
        if (
          goTo.predicate === undefined ||
          this._runPredicate(goTo.predicate)
        ) {
          validGoToIds.push(goTo.id);
        }
      }
      if (validGoToIds.length === 1) {
        done = true;
        this.__changeScene(validGoToIds[0]);
      } else if (validGoToIds.length > 1) {
        var randomNumber = this.random.uint32();
        var choice = randomNumber % validGoToIds.length;
        var chosenGoToId = validGoToIds[choice];
        done = true;
        this.__changeScene(chosenGoToId);
      }
    } else if (scene.goToRef) {
      // do some gotoref
      var validRefs = [];
      for (var s = 0; s < scene.goToRef.length; ++s) {
        var ref = scene.goToRef[s];
        if (ref.predicate === undefined || this._runPredicate(ref.predicate)) {
          validRefs.push(ref.id);
        }
      }
      if (validRefs.length === 1) {
        done = true;
        this.__changeScene(this.state.qualities[validRefs[0]]);
      } else if (validRefs.length > 1) {
        var c = this.random.uint32() % validRefs.length;
        var chosenRef = validRefs[c];
        done = true;
        this.__changeScene(this.state.qualities[chosenRef]);
      }
    }

    // dendrynexus: calculate checks
    // WHAT IF scenes have gotos and checks. huh. don't do that. Let's just say that is undefined behavior.
    var hasCheck = false;
    var successProb, isSuccess;
    if (
      scene.checkQuality &&
      scene.broadDifficulty &&
      scene.checkSuccessGoTo &&
      scene.checkFailureGoTo
    ) {
      var scaler = 0.6;
      if (scene.difficultyScaler) {
        scaler = scene.difficultyScaler;
      }
      successProb = calculateBroadDifficulty(
        this.state.qualities[scene.checkQuality] || 0,
        scene.broadDifficulty,
        scaler,
      );
      hasCheck = true;
    } else if (
      scene.checkQuality &&
      scene.narrowDifficulty &&
      scene.checkSuccessGoTo &&
      scene.checkFailureGoTo
    ) {
      var increment = 0.1;
      if (scene.difficultyIncrement) {
        increment = scene.difficultyIncrement;
      }
      successProb = calculateNarrowDifficulty(
        this.state.qualities[scene.checkQuality] || 0,
        scene.narrowDifficulty,
        increment,
      );
      hasCheck = true;
    }
    if (hasCheck) {
      isSuccess = rollDifficulty(successProb, this.random);
      // logic for changing the scene on success/failure of the check
      done = true;
      if (isSuccess) {
        this.__changeScene(scene.checkSuccessGoTo);
      } else {
        this.__changeScene(scene.checkFailureGoTo);
      }
    }

    // If we've not ended, nor found a valid go-to, then we try choices.
    if (!done) {
      this.choiceCache = this._compileChoices(scene);
      if (this.choiceCache === null) {
        // Explicitly disallowing game over keeps us stuck here.
        if (scene.gameOver !== false) {
          this.gameOver();
        }
      } else {
        this.displayChoices();
      }
    }
  };

  DendryEngine.prototype.achieve = function (achievementName) {
    if (this.state.achievementsEligible === false) return;
    // The persisted ledger records the real-world time of the first unlock.
    // Preserve any existing entry verbatim: in addition to keeping the first
    // timestamp stable, this leaves legacy numeric records unlocked with an
    // intentionally unknown date rather than silently backfilling them.
    if (
      !Object.prototype.hasOwnProperty.call(
        this.state.achievements,
        achievementName,
      )
    ) {
      this.state.achievements[achievementName] = {
        unlockedAt: new Date().toISOString(),
      };
    }
    // add a special quality named 'achievement_'
    this.state.qualities["achievement_" + achievementName] = 1;
    // add a new quality indicating that the achievement has been done for the current game
    this.state.qualities["game_achievement_" + achievementName] = 1;
    // set localStorage for achievement
    var achievementKey = this._achievementStorageKey();
    if (typeof localStorage !== "undefined" && achievementKey) {
      localStorage[achievementKey] = JSON.stringify(this.state.achievements);
    }
  };

  DendryEngine.prototype.__getChoiceSelectionData = function (idToInfoMap) {
    var result = [];
    for (var id in idToInfoMap) {
      var optionScene = this.game.scenes[id];
      var optionInfo = idToInfoMap[id];

      optionInfo.order = optionInfo.order || optionScene.order || 0;
      optionInfo.priority = optionInfo.priority || optionScene.priority || 1;
      // Because 'null' is a valid frequency, we can't use || to do this.
      if (optionInfo.frequency === undefined) {
        optionInfo.frequency = optionScene.frequency;
        if (optionInfo.frequency === undefined) {
          optionInfo.frequency = 100;
        }
      }
      // get variable frequencies
      if (optionScene.frequencyVar) {
        optionInfo.frequency = this.runExpression(optionScene.frequencyVar);
      }
      optionInfo.selectionPriority = 0; // Used by __filterByPriority

      result.push(optionInfo);
    }
    return result;
  };

  DendryEngine.prototype.__filterViewable = function (idToInfoMap) {
    var result = {};
    for (var id in idToInfoMap) {
      var thisScene = this.game.scenes[id];

      // This id fails if it is past its max visits.
      var maxVisits = thisScene.maxVisits;
      if (maxVisits !== undefined) {
        var visits = this.state.visits[id] || 0;
        if (visits >= maxVisits) {
          continue;
        }
      }
      if (thisScene.maxVisitsVar !== undefined) {
        maxVisits = this._runExpression(thisScene.maxVisitsVar);
        var v2 = this.state.visits[id] || 0;
        if (v2 >= maxVisits) {
          continue;
        }
      }

      // Fiter out scenes that can't be viewed.
      var canView = this._runPredicate(thisScene.viewIf, true);
      if (!canView) {
        continue;
      }

      // It passes otherwise.
      result[id] = idToInfoMap[id];
    }
    return result;
  };

  DendryEngine.prototype.__getChoiceIdsFromOptions = function (options) {
    var that = this;

    var choices = {};
    each(options, function (option) {
      // Filter out options that can't be viewed.
      if (!that._runPredicate(option.viewIf, true)) {
        return;
      }

      if (option.id.substr(0, 1) === "@") {
        // This is an id, use it.
        var trimmedId = option.id.substring(1);
        var choice = merge(option, { id: trimmedId });
        choices[trimmedId] = choice;
      } else {
        assert(option.id.substr(0, 1) === "#");
        // This is a tag, add all matching ids.
        var ids = that.game.tagLookup[option.id.substring(1)];
        objEach(ids, function (id) {
          if (choices[id] === undefined) {
            choices[id] = merge(option, { id: id });
          }
        });
      }
    });
    return choices;
  };

  // Code based on Undum (MIT License). See CREDITS.
  DendryEngine.prototype.__filterByPriority = function (
    choices,
    minChoices,
    maxChoices,
  ) {
    assert(
      minChoices === null || maxChoices === null || maxChoices >= minChoices,
    );
    var that = this;

    var committed = [];
    var candidates = [];
    var choice;

    // Work in descending priority order.
    choices.sort(function (a, b) {
      return b.priority - a.priority;
    });

    // First phase: we make sure we have at least our minimum number
    // of choices, and that we consider the minimum possible number of
    // priorities to reach that minimum.
    var lastPriority;
    for (var i = 0; i < choices.length; ++i) {
      choice = choices[i];
      if (choice.priority !== lastPriority) {
        if (lastPriority !== undefined) {
          // Priority has decreased, use the candidates if there are enough.
          if (minChoices === null || i >= minChoices) {
            break;
          }
        }

        // We're going on, so commit our current candidates.
        committed.push.apply(committed, candidates);
        candidates = [];
        lastPriority = choice.priority;
      }
      candidates.push(choice);
    }

    // Second phase: we commit as many candidates as we can without
    // exceeding our maximum.
    // TODO: think about tag choices vs builtin choices
    var committedChoices = committed.length;
    var totalChoices = committedChoices + candidates.length;
    if (maxChoices === null || maxChoices >= totalChoices) {
      // We can use all the candidates without exceeding our maximum.
      committed.push.apply(committed, candidates);
    } else {
      // Take a subset of the candidates, using their relative frequency.
      each(candidates, function (choice) {
        if (choice.frequency === null) {
          choice.selectionPriority = 0; // Always choose.
        } else {
          choice.selectionPriority = that.random.random() / choice.frequency;
        }
      });
      candidates.sort(function (a, b) {
        return a.selectionPriority - b.selectionPriority;
      });
      var extraChoices = maxChoices - committedChoices;
      var chosen = candidates.slice(0, extraChoices);
      committed.push.apply(committed, chosen);
    }

    return committed;
  };

  DendryEngine.prototype.__getChoiceDisplayData = function (choicesSelected) {
    var choiceOutput = [];
    var numChoosable = 0;

    for (var i = 0; i < choicesSelected.length; ++i) {
      var choice = choicesSelected[i];
      var choiceScene = this.game.scenes[choice.id];

      // Figure out if this choice can be chosen.
      var canChoose = true;
      if (choice.chooseIf) {
        canChoose = this._runPredicate(choice.chooseIf, true);
      }
      if (canChoose && choiceScene.chooseIf) {
        canChoose = this._runPredicate(choiceScene.chooseIf, true);
      }

      var title = choice.title || choiceScene.title;
      assert(title);

      var subtitle = null;
      if (!canChoose) {
        subtitle =
          choice.unavailableSubtitle || choiceScene.unavailableSubtitle;
      }
      if (!subtitle) {
        subtitle = choice.subtitle || choiceScene.subtitle;
      }

      var titleSnapshot = this._captureDisplayContent(title, false);
      var subtitleSnapshot = subtitle
        ? this._captureDisplayContent(subtitle, false)
        : null;
      var finalChoice = {
        id: choice.id,
        canChoose: canChoose,
        title: this._renderSnapshot(titleSnapshot, true),
        presentation: { title: titleSnapshot },
      };
      if (subtitle) {
        finalChoice.subtitle = this._renderSnapshot(subtitleSnapshot, true);
        finalChoice.presentation.subtitle = subtitleSnapshot;
      }
      var choiceImage =
        this._resolveImage(choice.choiceImage) ||
        this._resolveImage(choiceScene.choiceImage);
      if (choiceImage) {
        finalChoice.choiceImage = choiceImage;
      }
      // dendrynexus - add success/failure probabilities, and challenges.
      var successProb;
      if (
        choiceScene.checkQuality &&
        choiceScene.broadDifficulty &&
        choiceScene.checkSuccessGoTo &&
        choiceScene.checkFailureGoTo
      ) {
        var scaler = 0.6;
        if (choiceScene.difficultyScaler) {
          scaler = choiceScene.difficultyScaler;
        }
        successProb = calculateBroadDifficulty(
          this.state.qualities[choiceScene.checkQuality] || 0,
          choiceScene.broadDifficulty,
          scaler,
        );
        finalChoice.checkQuality = choiceScene.checkQuality;
        finalChoice.successProb = successProb;
        finalChoice.difficulty = displayDifficulty(successProb);
      } else if (
        choiceScene.checkQuality &&
        choiceScene.narrowDifficulty &&
        choiceScene.checkSuccessGoTo &&
        choiceScene.checkFailureGoTo
      ) {
        var increment = 0.1;
        if (choiceScene.difficultyIncrement) {
          increment = choiceScene.difficultyIncrement;
        }
        successProb = calculateNarrowDifficulty(
          this.state.qualities[choiceScene.checkQuality] || 0,
          choiceScene.narrowDifficulty,
          increment,
        );
        finalChoice.checkQuality = choiceScene.checkQuality;
        finalChoice.successProb = successProb;
        finalChoice.difficulty = displayDifficulty(successProb);
      }

      choiceOutput.push(finalChoice);
      if (canChoose) {
        ++numChoosable;
      }
    }

    return { choices: choiceOutput, numChoosable: numChoosable };
  };

  DendryEngine.prototype._compileChoices = function (scene) {
    assert(scene);

    var options = scene.options;
    var choiceOutput = [];
    var numChoosable = 0;
    if (options !== undefined) {
      var choiceIds = this.__getChoiceIdsFromOptions(options);
      choiceIds = this.__filterViewable(choiceIds);

      var validChoiceData = this.__getChoiceSelectionData(choiceIds);
      var minChoices = scene.minChoices || null;
      var maxChoices = scene.maxChoices || null;
      validChoiceData = this.__filterByPriority(
        validChoiceData,
        minChoices,
        maxChoices,
      );

      // Sort the result into display order.
      validChoiceData.sort(function (a, b) {
        return a.order - b.order;
      });

      // Now we've chosen our selection, get the final displayable data.
      var data = this.__getChoiceDisplayData(validChoiceData);
      choiceOutput = data.choices;
      numChoosable = data.numChoosable;
    }

    if (numChoosable === 0) {
      // We have no choosable options, so add the default option (NB:
      // this may take us over the max-choices limit).
      var root = this.state.rootSceneId;
      if (root !== this.state.sceneId) {
        var rootSceneChoose = this.game.scenes[root].chooseIf;
        if (!rootSceneChoose || this._runPredicate(rootSceneChoose, true)) {
          choiceOutput.push({
            id: root,
            title: "Continue...",
            canChoose: true,
          });
          ++numChoosable;
        }
      }
    }
    if (numChoosable > 0) {
      return choiceOutput;
    } else {
      return null;
    }
  };

  // dendrynexus - this returns a single available card from the given deck, formatted as an object of the type {id: id, title: title}
  DendryEngine.prototype._drawFromDeck = function (deckId) {
    var scene = this.game.scenes[deckId];
    var viewableScenes = this._compileChoices(scene);
    if (!viewableScenes) {
      return null;
    }
    var choosableScenes = [];
    var currentHand = this.state.currentHands[this.state.sceneId];
    if (!currentHand) {
      currentHand = [];
    }
    currentHand = currentHand.map((x) => x.id);
    for (var x of viewableScenes) {
      var choiceScene = this.game.scenes[x.id];
      // filter for whether the card is in the hand
      if (x.canChoose && choiceScene.isCard && currentHand.indexOf(x.id) < 0) {
        choosableScenes.push(x);
      }
    }
    if (!choosableScenes) {
      return null;
    }
    var randomNumber = this.random.uint32();
    var choice = randomNumber % choosableScenes.length;
    // this.state.currentRandomState = this.random.getState();
    return choosableScenes[choice];
  };

  // ------------------------------------------------------------------------

  // Marsaglia, George (July 2003). 'Xorshift RNGs'.
  // Journal of Statistical Software 8 (14).
  var Random = function (v, w, x, y, z) {
    this.getState = function () {
      return [v, w, x, y, z];
    };
    var uint32Multiply = function (a, b) {
      var aHigh = (a >> 16) & 0xffff;
      var aLow = a & 0xffff;
      var bHigh = (b >> 16) & 0xffff;
      var bLow = b & 0xffff;
      var prodHigh = (aHigh * bLow + aLow * bHigh) & 0xffff;
      return ((prodHigh << 16) >>> 0) + aLow * bLow;
    };
    this.uint32 = function () {
      var t = (x ^ (x >>> 7)) >>> 0;
      x = y;
      y = z;
      z = w;
      w = v;
      v = v ^ (v << 6) ^ ((t ^ (t << 13)) >>> 0);
      return uint32Multiply(y + y + 1, v) >>> 0;
    };
    this.random = function () {
      return this.uint32() * 2.3283064365386963e-10;
    };
  };

  var __next = 1;
  Random.fromUnique = function () {
    var seed = new Date().getTime();
    return Random.fromSeeds([seed, __next++]);
  };

  Random.fromTime = function () {
    return Random.fromSeeds([new Date().getTime()]);
  };

  Random.fromSeeds = function (seeds) {
    var v = 886756453;
    var w = 88675123;
    var x = 123456789;
    var y = 362436069;
    var z = 521288629;

    // The seed hashing function is based on Mash 0.9 (MIT License).
    // See CREDITS.
    var hashSeed = function (data) {
      data = data.toString();
      var n = 0xefc8249d;
      for (var i = 0; i < data.length; i++) {
        n += data.charCodeAt(i);
        var h = 0.02519603282416938 * n;
        n = h >>> 0;
        h -= n;
        h *= n;
        n = h >>> 0;
        h -= n;
        n += h * 0x100000000;
      }
      return (n >>> 0) * 2.3283064365386963e-10;
    };

    for (var i = 0; i < seeds.length; i++) {
      var hashedSeed = hashSeed(seeds[i]) * 0x100000000;
      v ^= hashedSeed;
      w ^= hashedSeed;
      x ^= hashedSeed;
      y ^= hashedSeed;
      z ^= hashedSeed;
    }
    return new Random(v, w, x, y, z);
  };

  Random.fromState = function (state) {
    return new Random(state[0], state[1], state[2], state[3], state[4]);
  };

  // ------------------------------------------------------------------------

  module.exports = {
    makeFunctionFromSource: makeFunctionFromSource,
    runActions: runActions,
    runPredicate: runPredicate,
    runExpression: runExpression,
    convertJSONToGame: convertJSONToGame,
    simpleContent: simpleContent,

    getCardinalNumber: getCardinalNumber,
    getOrdinalNumber: getOrdinalNumber,
    getUserQDisplay: getUserQDisplay,
    getFudgeDisplay: getFudgeDisplay,

    DendryEngine: DendryEngine,
    UserInterface: UserInterface,
    NullUserInterface: UserInterface,

    Random: Random,
  };
})();
