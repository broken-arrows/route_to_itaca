(function () {
  "use strict";

  const parlamentCompetition = (function () {
    var NEUTRAL = Object.freeze({ channeling: 1, conflict: 1, retention: 1 });
    // channeling: ability to convert existing Podemos momentum; conflict: appeal
    // against PSC during worsening relations; retention: resistance to recovery.
    var FEDERAL_LEFT_LEADERS = Object.freeze({
      "Joan Herrera": Object.freeze({
        channeling: 1,
        conflict: 1,
        retention: 1,
      }),
      "Lluís Rabell": Object.freeze({
        channeling: 0.8,
        conflict: 0.85,
        retention: 0.85,
      }),
      "Arcadi Oliveres": Object.freeze({
        channeling: 1.1,
        conflict: 1.25,
        retention: 1.1,
      }),
      "Xavier Domènech": Object.freeze({
        channeling: 1.1,
        conflict: 1.05,
        retention: 1.15,
      }),
      "Joan Coscubiela": Object.freeze({
        channeling: 0.9,
        conflict: 0.7,
        retention: 1.05,
      }),
      "Jaume Asens": Object.freeze({
        channeling: 1.1,
        conflict: 1.2,
        retention: 1.1,
      }),
      "Jéssica Albiach": Object.freeze({
        channeling: 1,
        conflict: 0.9,
        retention: 1.05,
      }),
    });
    // Catalan/federalist PSC branches resist conflict-driven departures better.
    var PSC_CONFLICT_EXPOSURE = Object.freeze({
      "Pere Navarro": 1.1,
      "Miquel Iceta": 1,
      "Àngel Ros": 0.65,
      "Montserrat Tura": 0.5,
      "Núria Parlon": 0.7,
    });

    function finite(value, fallback) {
      return typeof value === "number" && Number.isFinite(value)
        ? value
        : fallback;
    }
    function getFederalLeftLeadershipProfile(Q, activeFederalLeft) {
      var carrier =
        activeFederalLeft === "icv-euia" ? "icv" : activeFederalLeft;
      var name = Q[carrier + "_leader"];
      return Object.prototype.hasOwnProperty.call(FEDERAL_LEFT_LEADERS, name)
        ? FEDERAL_LEFT_LEADERS[name]
        : NEUTRAL;
    }

    function buildParlamentCompetitionTransfers(Q, context) {
      var requests = [];
      var support = context.support || {};
      var scale = clamp(finite(context.scaleCatSpa, 1), 0, 4);
      var psc = Math.max(0, finite(support.psc, 0));
      var fl = Math.max(0, finite(support.fl, 0));
      var profile = getFederalLeftLeadershipProfile(
        Q,
        context.activeFederalLeft,
      );
      var recovery = clamp(finite(Q.psc_recovery_mult, 0), 0, 2);
      var exposure = Object.prototype.hasOwnProperty.call(
        PSC_CONFLICT_EXPOSURE,
        Q.psc_leader,
      )
        ? PSC_CONFLICT_EXPOSURE[Q.psc_leader]
        : 1;
      function request(mechanism, from, to, amount) {
        if (Number.isFinite(amount) && amount > 0) {
          requests.push({
            mechanism: mechanism,
            from: from,
            to: to,
            amount: amount,
          });
        }
      }

      if (context.activeFederalLeft && psc > 0 && fl > 0) {
        // Signed response removes the old negative-noise-only ratchet. Stronger
        // PSC recovery protects against departures, instead of magnifying them.
        var conflict =
          (-finite(context.dCatSpa, 0) *
            0.06 *
            scale *
            exposure *
            profile.conflict) /
          (1 + 0.25 * recovery);
        if (conflict > 0)
          request("nonlinear.psc_federal_conflict", "psc", "fl", conflict);
        else request("nonlinear.psc_federal_conflict", "fl", "psc", -conflict);

        // Recovery competes for a limited pool; it cannot strip the federal left.
        var targetPscShare = clamp(
          0.5 + (0.1 * recovery) / profile.retention,
          0.5,
          0.7,
        );
        var recoveryGap = Math.max(0, (psc + fl) * targetPscShare - psc);
        request(
          "nonlinear.psc_federal_recovery",
          "fl",
          "psc",
          (recoveryGap * 0.018 * recovery) / profile.retention,
        );
      }

      var ppc = Math.max(0, finite(support.ppc, 0));
      var cs = Math.max(0, finite(support.cs, 0));
      // Movement supplies territorial salience; relations amplify it.
      var movementPressure = clamp(
        (finite(Q.independence_movement, 25) - 40) / 45,
        0,
        1,
      );
      var conflictPressure = clamp(
        (50 - finite(Q.cat_spa_relations, 50)) / 40,
        0,
        1,
      );
      var campaignMonths =
        finite(Q.next_election_time, Infinity) - finite(Q.time, 0);
      var campaign = Number.isFinite(campaignMonths)
        ? clamp(1 - Math.max(0, campaignMonths) / 6, 0, 1)
        : 0;
      // A unilateral, governing bloc pushes PSC voters to Cs; an agreement-only
      // or out-of-office bloc lets them settle back. Neutral near threat 0.41.
      var threat = Number.isFinite(context.threat)
        ? clamp(context.threat, 0, 1)
        : null;
      var threatPull = threat === null ? 1 : 0.3 + 1.7 * threat;
      var threatRelief = threat === null ? 1 : 1.4 - threat;
      if (cs > 0 || finite(Q.cs_parlament_s, 0) > 0) {
        var retention = (1 + 0.35 * recovery) / exposure;
        var outward =
          (psc *
            0.025 *
            movementPressure *
            movementPressure *
            (0.75 + 0.25 * conflictPressure) *
            threatPull) /
          retention /
          (1 + cs / Math.max(psc, 0.01));
        var inward =
          cs *
          0.008 *
          (1 - movementPressure) *
          (1 - movementPressure) *
          retention *
          threatRelief;

        var switching =
          (outward - inward) * (0.5 + 0.5 * campaign) * Math.min(scale, 2);
        if (switching > 0)
          request("nonlinear.psc_cs_movement", "psc", "cs", switching);
        else
          request("nonlinear.cs_psc_reconciliation", "cs", "psc", -switching);
      }
      var pool = ppc + cs;
      // A live Catalan organization or existing local voters makes Cs viable;
      // national launch amplifies competition, rather than creating votes.
      if (ppc > 0 && (cs > 0 || finite(Q.cs_parlament_s, 0) > 0)) {
        var salience =
          movementPressure * (0.75 + 0.25 * conflictPressure) * threatPull;
        var launch = Q.spa_cs_active === true ? 1 : 0;
        var viability = clamp(cs / pool / 0.15, 0.35, 1);
        // Persistent PP scandals increase Cs's share of the existing PPC/Cs pool.
        var corruption = clamp(finite(Q.corruption_pp, 0) / 100, 0, 1);
        var targetCsShare = Math.min(
          0.85,
          0.32 + 0.2 * salience + 0.12 * launch + 0.16 * corruption,
        );
        var gap = Math.max(0, pool * targetCsShare - cs);
        var rate = clamp(
          0.075 * (1 + 0.5 * launch + 0.35 * campaign) * scale * viability,
          0,
          0.3,
        );
        request("nonlinear.ppc_cs_competition", "ppc", "cs", gap * rate);
      }
      return requests;
    }

    return {
      buildParlamentCompetitionTransfers: buildParlamentCompetitionTransfers,
      getFederalLeftLeadershipProfile: getFederalLeftLeadershipProfile,
    };
  })();
  // Finite marginal participation stocks; settlement owns realized transfers.
  const parlamentParticipation = (function () {
    var AFFINITY = Object.freeze({
      icr: 0.18,
      il: 0.16,
      cup: 0.1,
      unio: 0.025,
      pdcat: 0.015,
      fl: 0.1,
      psc: 0.12,
      cs: 0.2,
      ppc: 0.08,
      vox: 0.01,
      fnc: 0.01,
    });
    // Relative reach among inactive voters: sovereignty, constitutional right,
    // and federal/centrist families. This is not proportional to current votes.
    var DEMOGRAPHICS = Object.freeze({
      buss: [0.65, 1.1, 0.65],
      ind: [0.85, 1.15, 1.15],
      middle: [1, 1, 1],
      young: [1.35, 0.8, 1.25],
      rural: [1.35, 0.65, 0.7],
      retired: [0.75, 0.9, 0.7],
      unemployed: [1.1, 1, 1.2],
    });
    var REACHABLE_ABSTENTION = 0.45;
    var MARGINAL_ACTIVE = 0.08;
    var ACTIVATION_RATE = 0.055;
    var RELEASE_RATE = 0.035;

    function finite(value, fallback) {
      return Number.isFinite(value) ? value : fallback;
    }
    function smooth(value) {
      var x = clamp(value, 0, 1);
      return x * x * (3 - 2 * x);
    }
    function group(family) {
      if (["icr", "il", "cup", "pdcat", "fnc"].includes(family)) return 0;
      if (["cs", "ppc", "vox"].includes(family)) return 1;
      return 2;
    }

    function resetParlamentParticipation(Q) {
      delete Q.parlament_participation;
      delete Q.parlament_disappointment;
    }

    function cellState(Q, context) {
      if (!Q.parlament_participation)
        Q.parlament_participation = { version: 1, cells: {} };
      var cells = Q.parlament_participation.cells;
      var key = context.province + "." + context.demographic;
      if (cells[key]) return cells[key];
      var demo = DEMOGRAPHICS[context.demographic] || [1, 1, 1];
      var weights = {};
      var carrierWeights = {};
      var total = 0;
      Object.keys(AFFINITY).forEach(function (family) {
        var weight = AFFINITY[family] * demo[group(family)];
        weights[family] = weight;
        total += weight;
        var carrier = context.carriers[family];
        if (carrier)
          carrierWeights[carrier] = (carrierWeights[carrier] || 0) + weight;
      });
      var inactivePool =
        Math.max(0, finite(context.support.abstain, 0)) * REACHABLE_ABSTENTION;
      var state = {};
      Object.keys(weights).forEach(function (family) {
        var carrier = context.carriers[family];
        // Several latent families can share one ballot carrier. Count its
        // initial marginal active support once, divided among those families.
        var active = carrier
          ? (Math.max(0, finite(context.support[carrier], 0)) *
              MARGINAL_ACTIVE *
              weights[family]) /
            carrierWeights[carrier]
          : 0;
        state[family] = {
          active: active,
          inactive: (inactivePool * weights[family]) / total,
        };
      });
      cells[key] = state;
      return state;
    }

    function buildParlamentParticipationTransfers(Q, context) {
      var state = cellState(Q, context);
      var conflict = smooth((60 - finite(Q.cat_spa_relations, 60)) / 60);
      var movement = smooth((finite(Q.independence_movement, 25) - 25) / 70);
      var months = finite(Q.next_election_time, Infinity) - finite(Q.time, 0);
      var proximity = Number.isFinite(months)
        ? clamp(1 - Math.max(0, months) / 6, 0, 1)
        : 0;
      var speed = 0.35 + 0.65 * proximity;
      var requests = [];
      Object.keys(state).forEach(function (family) {
        if (!context.carriers[family]) return;
        if (family === "cs") {
          // Cs responds to current support; depletion and falling relative
          // appeal produce diminishing returns.
          var cs = Math.max(0, finite(context.support[context.carriers.cs], 0));
          var abstention = Math.max(
            0,
            finite(context.support[context.carriers.abs], 0),
          );
          var threatPull = Number.isFinite(context.threat)
            ? 0.3 + 1.7 * clamp(context.threat, 0, 1)
            : 1;
          var csPressure = clamp(
            movement * (0.82 + 0.18 * conflict) * threatPull,
            0,
            1,
          );
          var csFlow =
            (abstention * 0.012 * csPressure * speed) /
              (1 + cs / Math.max(abstention, 0.01)) -
            cs * 0.01 * (1 - csPressure) * (1 - 0.5 * proximity);
          if (Math.abs(csFlow) > 1e-12)
            requests.push({
              mechanism:
                csFlow > 0
                  ? "nonlinear.cs_mobilization"
                  : "nonlinear.cs_demobilization",
              from: csFlow > 0 ? "abs" : "cs",
              to: csFlow > 0 ? "cs" : "abs",
              amount: Math.abs(csFlow),
            });
          return;
        }
        var kind = group(family);
        var pressure =
          kind === 0
            ? 0.55 * movement + 0.25 * conflict + 0.2 * movement * conflict
            : kind === 1
              ? 0.9 * conflict + 0.1 * movement * conflict
              : 0.35 * conflict;
        var stock = state[family];
        // Opposing rates act on a finite stock. Stable conditions converge;
        // cooling conditions release marginal voters instead of resetting them
        // on election day. Incoming votes cannot be spent within the same tick.
        var amount =
          stock.inactive * ACTIVATION_RATE * pressure * speed -
          stock.active * RELEASE_RATE * (1 - pressure) * (1 - 0.5 * proximity);
        if (Math.abs(amount) < 1e-12) return;
        var mobilizing = amount > 0;
        requests.push({
          mechanism: mobilizing
            ? "nonlinear.participation_mobilization"
            : "nonlinear.participation_disengagement",
          from: mobilizing ? "abs" : family,
          to: mobilizing ? family : "abs",
          amount: Math.abs(amount),
          // Only voters actually demobilized by this stock are known returners.
          // Initial latent abstention still counts as new bloc recruitment.
          returningAmount: mobilizing
            ? Math.min(amount, stock.returning || 0)
            : 0,
          // Ephemeral settlement callback, never stored in Q or save data.
          // Only realized transfers change memory; clipped/unavailable requests
          // leave the capacity available for a later tick.
          onSettled: function (realized) {
            var change = mobilizing ? realized : -realized;
            stock.active += change;
            stock.inactive -= change;
            stock.returning = mobilizing
              ? Math.max(0, (stock.returning || 0) - realized)
              : (stock.returning || 0) + realized;
          },
        });
      });
      return requests;
    }

    return {
      buildParlamentParticipationTransfers:
        buildParlamentParticipationTransfers,
      resetParlamentParticipation: resetParlamentParticipation,
    };
  })();

  // --- CONSTANTS & MAPPINGS ---

  const FAMILIES = [
    "icr",
    "il",
    "cup",
    "unio",
    "pdcat",
    "fl",
    "psc",
    "cs",
    "ppc",
    "vox",
    "fnc",
    "abs",
  ];

  // Macro Constants
  // Fitted so the IRL-like path averages real Catalan GDP 2013-19 after the
  // usual drags (cat_spa, independence, Madrid/Generalitat colour, laws).
  const STRUCTURAL_GDP_DEFAULT = {
    2012: -0.8,
    2013: 0.25,
    2014: 3.46,
    2015: 4.93,
    2016: 4.59,
    2017: 4.37,
    2018: 3.36,
    2019: 2.88,
  };

  // Catalan GDP deflator, annual % change. Idescat, Comptes economics anuals
  // de Catalunya, Revisio estadistica 2024 (PIBA): nominal GDP growth over
  // volume growth. Later years use the 1.5 fallback (Spain 2019 1.4).
  const GDP_DEFLATOR_BY_YEAR = {
    2012: -0.1,
    2013: 0.9,
    2014: 0.0,
    2015: 0.7,
    2016: 0.2,
    2017: 1.0,
    2018: 1.5,
    2019: 1.7,
  };

  // Implicit interest rate on Generalitat debt, % a year: executed chapter 3
  // (despeses financeres, obligacions reconegudes; Idescat AEC table 15646)
  // over the mean of the opening and closing PDE debt stock (Banco de Espana
  // BE 13.6). Interest 1,743 M EUR (2012), 1,923 (2014), 1,202 (2015),
  // 583 (2016), 802 (2019). The fall is the FLA: state loans at ~1% from 2014
  // and 0% in 2015-16. Chapter 3 covers the Generalitat administration only,
  // so this slightly understates the rate on the whole PDE perimeter.
  // Later years use the 1.0 fallback (2020 1.0, 2021 0.9).
  const EFFECTIVE_INTEREST_BY_YEAR = {
    2012: 3.6,
    2013: 3.2,
    2014: 3.1,
    2015: 1.75,
    2016: 0.8,
    2017: 1.05,
    2018: 1.1,
    2019: 1.0,
  };

  // Market spread over State (FLA) money after leaving the FLA, % a year, by
  // Q.debt_rating (8 = BBB-). Catalan 3-year paper traded ~2.2-3.3 pp over
  // Spain at BB/B+ in 2016-17 (Bloomberg); investment-grade spreads are
  // estimates. Below 8 the market is shut and fla_return follows at once.
  const MARKET_SPREAD_BY_RATING = { 8: 0.8, 9: 0.5, 10: 0.3, 11: 0.2, 12: 0.2 };
  const MARKET_SPREAD_JUNK = 2.5;
  // Share of the stock refinanced at market rates each year after leaving the
  // FLA (Catalan market debt rolled over ~12-17 % a year in 2012-19, BdE).
  const MARKET_REFINANCING = 0.15;

  // Reads an annual-average table at the current month: each year's value sits
  // at mid-year and the months in between interpolate linearly, so a rate
  // has no January step. Years before the table take its first value.
  function annualRateAt(table, fallback, year, month) {
    const first = Math.min(...Object.keys(table).map(Number));
    const value = (y) => table[y] ?? (y < first ? table[first] : fallback);
    const t = year + (month - 1) / 12 - 5.5 / 12; // years after a mid-year anchor
    const y0 = Math.floor(t);
    const f = t - y0;
    return value(y0) * (1 - f) + value(y0 + 1) * f;
  }

  // Employment changes move population only among these four demographic
  // buckets. The split follows demographics_data/README.md; young, retired,
  // and rural populations are deliberately outside this monthly flow.
  const PARLAMENT_EMPLOYMENT_DEMOS = ["buss", "ind", "middle"];
  const PARLAMENT_EMPLOYMENT_SHARES = {
    buss: 0.15,
    ind: 0.3,
    middle: 0.55,
  };
  const PARLAMENT_RECOVERY_LAG = {
    barcelona: 1.1,
    girona: 1.0,
    tarragona: 0.9,
    lleida: 0.8,
  };
  const PARLAMENT_VOTE_DRIVERS = [
    "independence_movement",
    "independence_trust",
    "social_dissent",
    "welfare",
    "cat_spa_relations",
    "unemployment",
    "podemos_channeling",
  ];
  const PARLAMENT_INDY_MOVEMENT_VOTE_RESPONSE = 0.6;

  // Relative sensitivities of the live ERC electoral leader. Missing profiles
  // (including Junqueras and older saves) use the existing voter model.
  const ERC_ELECTORAL_PROFILES = new Map([
    [
      "Marta Rovira",
      {
        matrix: { driver: "unemployment", targetOffset: -0.018 },
        economy: {
          provinces: ["barcelona", "tarragona"],
          demographics: ["ind", "unemployed"],
          welfare: 0.25,
        },
        congreso: { economy: 0.15 },
        local: { redBelt: 2, interior: 0.75 },
      },
    ],
    [
      "Pere Aragonès",
      {
        matrix: { driver: "independence_movement", scale: 0.85 },
        economy: {
          provinces: ["barcelona", "tarragona"],
          demographics: ["middle", "ind"],
          government: 0.25,
        },
        congreso: { confrontation: -0.15, dialogue: 0.2 },
        local: { services: 1.5 },
      },
    ],
    [
      "Raül Romeva",
      {
        matrix: {
          driver: "independence_trust",
          scale: 1.05,
          demographics: { middle: 0.1 },
          provinces: { barcelona: 0.05, girona: 0.05 },
          shared: 0.05,
        },
        congreso: { confrontation: 0.06, shared: 0.09 },
        local: { barcelona: 0.8, interior: 0.6 },
      },
    ],
    [
      "Carme Forcadell",
      {
        matrix: {
          driver: "independence_movement",
          scale: 1.12,
          demographics: { young: 0.08, rural: 0.08 },
          provinces: { girona: 0.1, lleida: 0.1 },
        },
        congreso: { confrontation: 0.2 },
        local: { mobilisedRedBelt: 0.5, mobilisedInterior: 2 },
      },
    ],
  ]);

  function ercEconomicTarget(profile, province, demographic) {
    return (
      profile?.economy?.provinces.includes(province) &&
      profile.economy.demographics.includes(demographic)
    );
  }

  function ercInGeneralitat(Q) {
    return (Q.cat_coalition || []).some(
      (p) => p === "erc" || coalitionFamilies(Q, p)?.includes("il"),
    );
  }

  function ercLocalAppeal(Q) {
    const local = ERC_ELECTORAL_PROFILES.get(Q.erc_leader)?.local;
    if (!local)
      return { carrier: "erc", barcelona: 0, redBelt: 0, interior: 0 };
    const mobilisation = clamp(
      ((Q.independence_movement ?? 50) - 50) / 20,
      0,
      1,
    );
    const services =
      local.services && ercInGeneralitat(Q)
        ? clamp(((Q.welfare_index ?? 50) - 50) / 15, 0, 1)
        : 0;
    return {
      carrier: cardCoalitionCarrier(Q, "barcelona", null, null, "erc"),
      barcelona: local.barcelona || 0,
      redBelt:
        (local.redBelt || 0) +
        (local.mobilisedRedBelt || 0) * mobilisation +
        (local.services || 0) * services,
      interior:
        (local.interior || 0) + (local.mobilisedInterior || 0) * mobilisation,
    };
  }

  const PARLAMENT_SIGNALS = ["independence_movement", "independence_trust"];

  // Persist the last electoral observation, not the opening of the macro tick:
  // authored events can change these signals between monthly updates.
  function resetParlamentSignalBaseline(Q) {
    Q.parlament_signal_baseline = Object.fromEntries(
      PARLAMENT_SIGNALS.map((signal) => [signal, Q[signal]]),
    );
  }

  // Optional calibration diagnostic (disabled during normal gameplay)
  function recordParlamentVoteTrace(Q, mechanism, target, weightedDelta) {
    if (
      Q.parlament_vote_trace_enabled !== true ||
      !Number.isFinite(weightedDelta) ||
      Math.abs(weightedDelta) < 1e-15
    )
      return;
    if (!Q.parlament_vote_trace) {
      Q.parlament_vote_trace = { ticks: 0, mechanisms: {} };
    }
    const mechanisms = Q.parlament_vote_trace.mechanisms;
    if (!mechanisms[mechanism]) mechanisms[mechanism] = {};
    mechanisms[mechanism][target] =
      (mechanisms[mechanism][target] || 0) + weightedDelta;
  }

  const parlament_NONLIN_DEMO_SCALE = {
    buss: {
      dissent: 0.4,
      welfare: 0.6,
      cat_spa: 1.2,
      cup_trust: 0.5,
      channeling: 0.25,
    },
    ind: {
      dissent: 1.6,
      welfare: 0.8,
      cat_spa: 0.8,
      cup_trust: 0.8,
      channeling: 1.1,
    },
    middle: {
      dissent: 1.0,
      welfare: 1.0,
      cat_spa: 1.0,
      cup_trust: 1.0,
      channeling: 0.85,
    },
    young: {
      dissent: 1.8,
      welfare: 1.4,
      cat_spa: 0.9,
      cup_trust: 1.6,
      channeling: 1.4,
    },
    retired: {
      dissent: 0.4,
      welfare: 1.8,
      cat_spa: 0.6,
      cup_trust: 0.4,
      channeling: 0.2,
    },
    rural: {
      dissent: 0.8,
      welfare: 0.7,
      cat_spa: 1.5,
      cup_trust: 0.6,
      channeling: 0.45,
    },
    unemployed: {
      dissent: 2.0,
      welfare: 0.5,
      cat_spa: 1.0,
      cup_trust: 0.9,
      channeling: 1.3,
    },
  };

  const parlament_NONLIN_PROV_SCALE = {
    barcelona: {
      dissent: 1.0,
      welfare: 1.0,
      cat_spa: 1.0,
      cup_trust: 1.0,
      channeling: 1.2,
    },
    girona: {
      dissent: 1.1,
      welfare: 0.9,
      cat_spa: 1.4,
      cup_trust: 1.2,
      channeling: 0.65,
    },
    lleida: {
      dissent: 0.8,
      welfare: 0.9,
      cat_spa: 1.1,
      cup_trust: 0.8,
      channeling: 0.45,
    },
    tarragona: {
      dissent: 1.0,
      welfare: 1.1,
      cat_spa: 0.8,
      cup_trust: 0.9,
      channeling: 0.85,
    },
  };

  const PARLAMENT_MATRICES = {
    BASE_T: [
      [0.057, 0.038, 0.0, 0.0, 0.0, -0.0285, 0.0],
      [0.209, 0.114, 0.0, 0.0, 0.0, 0.0, 0.0],
      [0.0195, -0.014625, 0.0, 0.0, 0.0, 0.0, 0.0],
      [0.008, 0.015, 0.0, 0.0, 0.0, 0.0, 0.0],
      [0.01, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0],
      [-0.02, 0.0, 0.0, 0.0, 0.0, 0.025, 0.0],
      [-0.004, 0.0, 0.0, 0.0, 0.0, -0.02, 0.0],
      [-0.021, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      [-0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      [-0.008, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      [0.005, -0.01, 0.0, 0.0, 0.0, 0.0, 0.0],
      [-0.231, -0.16, 0.0, 0.0, 0.0, 0.025, 0.0],
    ],
    _DELTA_T: {
      buss: [
        [-0.0114, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.1463, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0016, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.0315, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.016, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.1784, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      ],
      ind: [
        [-0.0342, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.1045, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.02, 0.0, 0.0, 0.0, 0.0, 0.0125, 0.0],
        [0.002, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.0168, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.17999999999999997, 0.0, 0.0, 0.0, 0.0, -0.0125, 0.0],
      ],
      middle: [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      ],
      young: [
        [-0.0285, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.1672, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.039, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.18600000000000003, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      ],
      retired: [
        [0.0171, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.0836, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.002, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.07200000000000001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      ],
      rural: [
        [0.0342, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.1672, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0028, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0189, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.036000000000000004, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.26880000000000004, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      ],
      unemployed: [
        [-0.0342, 0.0, 0.0, 0.0, 0.0, -0.0285, 0.0],
        [-0.0836, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.02, 0.0, 0.0, 0.0, 0.0, 0.0125, 0.0],
        [-0.002, 0.0, 0.0, 0.0, 0.0, -0.01, 0.0],
        [-0.0168, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.162, 0.0, 0.0, 0.0, 0.0, 0.027499999999999997, 0.0],
      ],
    },
    _DELTA_PROV: {
      barcelona: [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      ],
      girona: [
        [0.0228, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0627, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.010000000000000002, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.0126, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.09800000000000002, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      ],
      lleida: [
        [0.0285, 0.0, 0.0, 0.0, 0.0, -0.0114, 0.0],
        [-0.0418, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.00975, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, -0.0075000000000000015, 0.0],
        [0.0125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0063, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.005499999999999989, 0.0, 0.0, 0.0, 0.0, 0.019499999999999997, 0.0],
      ],
      tarragona: [
        [-0.0114, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.0209, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0075000000000000015, 0.0],
        [
          -0.0075000000000000015, 0.0, 0.0, 0.0, 0.0, -0.007999999999999998,
          0.0,
        ],
        [0.0084, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.03349999999999999, 0.0, 0.0, 0.0, 0.0, 0.000499999999999997, 0.0],
      ],
    },
  };

  const federalLeftChannelMultiplier = {
    icv: 0.2,
    "icv-euia": 0.2,
    csqp: 1.0,
    cecp: 0.8,
    ecp: 0.65,
  };

  // --- UTILS ---

  // Keep the stream in qualities so save/load restores the next draw. A
  // separate stream leaves Dendry's routing and UI animations independent.
  function initRandom(Q, seed) {
    if (Number.isInteger(Q.game_random_state)) return;
    Q.game_random_seed =
      (seed === undefined ? Math.floor(Math.random() * 4294967296) : seed) >>>
      0;
    Q.game_random_state = Q.game_random_seed;
  }

  function random(Q) {
    // Saves predating the stream use a fixed initial seed: repeatedly loading
    // the same old save must not generate fresh luck before it is saved again.
    initRandom(Q, 0);
    // Mulberry32; uint32 state and output in [0, 1), including for seed zero.
    let value = (Q.game_random_state =
      (Q.game_random_state + 0x6d2b79f5) >>> 0);
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  }

  // Shared by initial setup, cabinet formation and both initiative outcomes.
  function governmentPlayerControl(Q) {
    const player = Q.player_party;
    const cabinet = Q.cat_coalition || [];
    const list = ["jxsi", "jxcat"].find(
      (list) =>
        cabinet.includes(list) &&
        (Q["player_in_" + list] || Q[player + "_in_" + list]),
    );
    if (list) {
      const cup = Q["cup_in_" + list]
        ? clamp(Number(Q[list + "_cup_formation_num"]) || 10, 0, 100) / 100
        : 0;
      const erc = clamp(Number(Q[list + "_formation_num"]) || 50, 0, 100) / 100;
      return player === "cup"
        ? cup
        : (player === "erc" ? erc : 1 - erc) * (1 - cup);
    }
    const current = (party) =>
      party === "ciu"
        ? Q.parlament_current_ciu || party
        : party === "federal_left"
          ? Q.parlament_current_icv || party
          : party;
    const fields = [
      "president_party",
      "vicepresident_party",
      "economy_minister_party",
      "health_minister_party",
      "education_minister_party",
      "bnl_minister_party",
      "territory_minister_party",
      "foreign_minister_party",
      "interior_minister_party",
    ];
    return (
      fields.filter((field) => {
        const holder = Q[field];
        return (
          current(
            ["indp.", "ind.", "independent"].includes(holder)
              ? Q.president_party
              : holder,
          ) === player
        );
      }).length / fields.length
    );
  }

  function governmentInitiativeTimer(Q) {
    return Math.min(
      12,
      Math.round(6 + 6 * governmentPlayerControl(Q)) +
        Math.floor(random(Q) * 3) -
        1,
    );
  }

  function gaussianRandom(Q, mean = 0, stdev = 1) {
    let u = 1 - random(Q);
    let v = random(Q);
    let z = Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
    return z * stdev + mean;
  }

  function clamp(val, min, max) {
    return Math.max(min, Math.min(max, val));
  }

  function familyOf(party, pdcat_split = false, unio_split = false) {
    switch (party) {
      case "ciu":
      case "cdc":
      case "dl":
      case "junts":
      case "jxcat":
        return "icr";
      case "pdcat":
        return pdcat_split ? "pdcat" : "icr";
      case "udc":
      case "unio":
        return unio_split ? "unio" : "icr";
      case "erc":
        // Indy-Left family slot. SI is intentionally left out (it phases out).
        return "il";
      case "cup":
        return "cup";
      case "icv":
      case "icv-euia":
      case "csqp":
      case "cecp":
      case "ecp":
        return "fl";
      case "pp":
      case "ppc":
        return "ppc";
      case "psoe":
      case "psc":
        return "psc";
      case "vox":
        return "vox";
      case "fnc":
      case "pxc":
        return "fnc";
      case "abstain":
        return "abs";
      default:
        return party;
    }
  }

  // Coalition lists (JxSí / JxCat) absorb the family deltas of the parties folded
  // into them. Membership is driven SOLELY by the *_in_* flags set at formation,
  // so a component that is NOT folded in (e.g. CUP when cup_in_jxsi is false)
  // keeps receiving its own delta and stays a live party. The icr base is
  // unconditional because the coalition cannot exist without its CiU-bloc core.
  const COALITION_PARTIES = ["jxsi", "jxcat"];

  function coalitionFamilies(Q, party) {
    switch (party) {
      case "jxsi": {
        // JxSí = CiU-bloc (icr) + ERC (il) concentration list, + CUP if folded.
        const fams = ["icr"];
        if (Q.erc_in_jxsi) fams.push("il");
        if (Q.cup_in_jxsi) fams.push("cup");
        return fams;
      }
      case "jxcat": {
        // JxCat = post-CDC (icr) space; ERC/CUP only if folded in.
        const fams = ["icr"];
        if (Q.erc_in_jxcat) fams.push("il");
        if (Q.cup_in_jxcat) fams.push("cup");
        return fams;
      }
      default:
        return null;
    }
  }

  function parlamentActiveParties(Q, provinces, demographics) {
    const active = new Set(["abstain"]);
    for (const p of Q.parties || []) {
      if (
        provinces.some((province) =>
          demographics.some(
            (demo) =>
              Number(Q[`${p}_parlament_${province}_${demo}_support`]) > 0,
          ),
        )
      )
        active.add(p);
    }
    if (Q.fnc_formed && Q.pxc_dissolved) active.add("fnc");
    if (Q.pxc_dissolved) active.delete("pxc");
    if (Q.vox_active) active.add("vox");
    for (const p of [Q.parlament_current_ciu, Q.parlament_current_icv])
      if (p) active.add(p);
    return active;
  }

  function parlamentFamilyCarriers(Q, prov, demo, knownActiveParties) {
    const parties = [...new Set([...(Q.parties || []), "abstain"])];
    const active =
      knownActiveParties ||
      parlamentActiveParties(
        Q,
        Q.parlament_constituencies || [prov],
        Q.parlament_demographics || [demo],
      );
    const live = (p) => parties.includes(p) && active.has(p);
    const carriers = {};
    for (const p of parties) {
      const family = familyOf(p, Q.pdcat_split, Q.unio_split);
      if (live(p) && !carriers[family]) carriers[family] = p;
    }
    // Eligibility is national: a live party may gain in a cell where it has no
    // voters yet. Prefer the canonical successor over stale predecessor cells.
    for (const [family, p] of [
      ["icr", Q.parlament_current_ciu],
      ["fl", Q.parlament_current_icv],
    ]) {
      if (live(p)) carriers[family] = p;
    }
    for (const p of COALITION_PARTIES) {
      if (live(p))
        for (const f of coalitionFamilies(Q, p) || []) carriers[f] = p;
    }
    if (!Q.unio_split) carriers.unio = carriers.icr;
    if (!Q.pdcat_split) carriers.pdcat = carriers.icr;
    return carriers;
  }

  // Settle all monthly requests against opening support. Incoming voters cannot
  // fund another outgoing request in the same tick, and list-internal moves cancel.
  function applyParlamentTransfers(
    Q,
    prov,
    demo,
    matrixDeltas,
    transfers,
    traceWeight = 0,
    knownCarriers,
    recruitmentScale = 1,
    independenceLossScale = 1,
  ) {
    const parties = [...new Set([...(Q.parties || []), "abstain"])];
    const key = (party) => `${party}_parlament_${prov}_${demo}_support`;
    const opening = Object.fromEntries(
      parties.map((p) => [p, Math.max(0, Number(Q[key(p)]) || 0)]),
    );
    const carriers = knownCarriers || parlamentFamilyCarriers(Q, prov, demo);
    const requestedMatrix = {};
    FAMILIES.forEach((f, i) => {
      const value =
        Number(
          Array.isArray(matrixDeltas) ? matrixDeltas[i] : matrixDeltas?.[f],
        ) || 0;
      const p = carriers[f];
      if (p) requestedMatrix[p] = (requestedMatrix[p] || 0) + value;
      else
        recordParlamentVoteTrace(
          Q,
          "correction.matrix_unrouted",
          f,
          -value * traceWeight,
        );
    });
    // Representation makes FNC a rival for far-right recruitment. Redirect
    // 30% of positive VOX matrix gains, preserving the original donor budget.
    // Outgoing VOX voters retain their full response.
    if (Q.fnc_parlament_s > 0 && requestedMatrix.vox > 0 && carriers.fnc) {
      const diverted = 0.3 * requestedMatrix.vox;
      requestedMatrix.vox -= diverted;
      requestedMatrix[carriers.fnc] =
        (requestedMatrix[carriers.fnc] || 0) + diverted;
      recordParlamentVoteTrace(
        Q,
        "correction.fnc_vox_appeal",
        "vox",
        -diverted * traceWeight,
      );
      recordParlamentVoteTrace(
        Q,
        "correction.fnc_vox_appeal",
        "fnc",
        diverted * traceWeight,
      );
    }
    const gainTotal = Object.values(requestedMatrix).reduce(
      (n, v) => n + Math.max(0, v),
      0,
    );
    const lossTotal = Object.values(requestedMatrix).reduce(
      (n, v) => n + Math.max(0, -v),
      0,
    );
    const matrixVolume = Math.min(gainTotal, lossTotal);
    const outgoing = {};
    const matrixLosses = {};
    for (const [p, delta] of Object.entries(requestedMatrix)) {
      if (delta < 0) {
        matrixLosses[p] =
          -delta * (lossTotal > 0 ? matrixVolume / lossTotal : 0);
        outgoing[p] = matrixLosses[p];
      }
    }
    const requests = [];
    for (const request of transfers || []) {
      let { from, to, amount, mechanism } = request;
      if (!Number.isFinite(amount) || amount === 0) continue;
      if (amount < 0) {
        [from, to] = [to, from];
        amount = -amount;
      }
      const source = carriers[from];
      const destinations = [
        {
          to,
          amount,
          mechanism,
          onSettled: request.onSettled,
          returningAmount: request.returningAmount,
        },
      ];
      if (carriers[to] === "vox" && Q.fnc_parlament_s > 0 && carriers.fnc) {
        destinations[0].amount *= 0.7;
        destinations.push({
          to: "fnc",
          amount: amount * 0.3,
          mechanism: "nonlinear.fnc_vox_competition",
          returningAmount: 0,
        });
      }
      for (const route of destinations) {
        const destination = carriers[route.to];
        let amount = route.amount;
        recordParlamentVoteTrace(
          Q,
          `requested.${route.mechanism}`,
          from,
          -amount * traceWeight,
        );
        recordParlamentVoteTrace(
          Q,
          `requested.${route.mechanism}`,
          route.to,
          amount * traceWeight,
        );
        // Unavailable destinations and transfers back into the donor retain voters.
        if (!source || !destination || source === destination) continue;
        if (isIndependenceRecruitment(source, destination)) {
          const returning = Math.min(
            amount,
            Math.max(0, route.returningAmount || 0),
          );
          amount = returning + (amount - returning) * recruitmentScale;
        } else if (isIndependenceRecruitment(destination, source)) {
          amount *= independenceLossScale;
        }
        requests.push({
          from,
          to: route.to,
          source,
          destination,
          amount,
          mechanism: route.mechanism,
          onSettled: route.onSettled,
        });
        outgoing[source] = (outgoing[source] || 0) + amount;
      }
    }

    const scale = (p) =>
      outgoing[p] > 0 ? Math.min(1, opening[p] / outgoing[p]) : 1;
    const changes = {};
    const add = (p, value) => {
      changes[p] = (changes[p] || 0) + value;
    };
    let realizedMatrixVolume = 0;
    const realizedMatrix = {};
    for (const [p, amount] of Object.entries(matrixLosses)) {
      const realized = amount * scale(p);
      realizedMatrix[p] = -realized;
      realizedMatrixVolume += realized;
    }
    for (const [p, delta] of Object.entries(requestedMatrix)) {
      if (delta > 0)
        realizedMatrix[p] =
          gainTotal > 0 ? (delta / gainTotal) * realizedMatrixVolume : 0;
      const realized = realizedMatrix[p] || 0;
      add(p, realized);
      recordParlamentVoteTrace(
        Q,
        "matrix.realized",
        `party:${p}`,
        realized * traceWeight,
      );
      recordParlamentVoteTrace(
        Q,
        "correction.matrix_settlement",
        `party:${p}`,
        (realized - delta) * traceWeight,
      );
    }
    const notifications = [];
    for (const request of requests) {
      const amount = request.amount * scale(request.source);
      add(request.source, -amount);
      add(request.destination, amount);
      recordParlamentVoteTrace(
        Q,
        request.mechanism,
        request.from,
        -amount * traceWeight,
      );
      recordParlamentVoteTrace(
        Q,
        request.mechanism,
        request.to,
        amount * traceWeight,
      );
      if (typeof request.onSettled === "function")
        notifications.push([request.onSettled, amount]);
    }
    for (const [p, delta] of Object.entries(changes))
      Q[key(p)] = Math.max(0, opening[p] + delta);
    for (const [notify, amount] of notifications) notify(amount);
    return changes;
  }

  function getGovKey(coalition, map, defaultVal) {
    if (!coalition || coalition.length === 0) return defaultVal;
    return map[coalition[0]] || defaultVal;
  }

  function getArrowGoodUp(oldVal, newVal) {
    if (newVal > oldVal) return '<img src="img/arrowup.png"> ';
    if (newVal < oldVal) return '<img src="img/arrowdown.png"> ';
    return "";
  }

  function getArrowBadUp(oldVal, newVal) {
    if (newVal > oldVal)
      return '<img src="img/arrowdown.png" style="transform: rotate(180deg);"> ';
    if (newVal < oldVal)
      return '<img src="img/arrowup.png" style="transform: rotate(180deg);"> ';
    return "";
  }

  // ===========================================================================
  // POLICY MODIFIER LAYER  ("laws & executive actions" plug-in point)
  //
  // A law is plain data:
  //
  //   {
  //     id: "rent_control_2015",
  //     title: "Rent Control",
  //     icon: "img/community_icon.svg", // omit to keep a modifier out of the law grid
  //     colour: "green",               // gray | orange | red | green
  //     description: "Limits rent increases for protected tenants.",
  //     targets: {
  //       welfare_index_growth: 0.15,    // points of the welfare target while active
  //       gdp_growth:          -0.10,    // added into gdp_target each tick
  //       social_dissent_eq:   -3.0,     // added into dissent equilibrium
  //     },
  //     ramp_ticks: 6,                   // optional: linear ramp-in (0/undef = instant)
  //     fiscal_ticks: 12,                // optional: finite, reversible surplus adjustment
  //     expires: { year: 2019 },         // optional: auto-deactivate (sunset clause)
  //   }
  //
  // Registering:   G.registerLaw(Q, RENT_CONTROL_LAW)
  // Repealing:     G.deactivateLaw(Q, "rent_control_2015", "Repealed: ...", false, "red")
  // Sunset:       G.deactivateLaw(Q, "rent_control_2015", undefined, true)
  //
  // RECOMMENDED BALANCE:
  // Nonfiscal rows recommend target rates; the fiscal row recommends SETTLED
  // TOTALS, not monthly rates. Use fiscal_ticks:12 for ordinary policies or 24
  // for longer programmes. Sum rate * min(tick / ramp_ticks, 1) over that window
  // (scale=1 without a ramp). Example: .02 for 12 ticks = .24; .05 for 24 ticks
  // with a 9-tick ramp = 1.00. Do not multiply a settled total by 12 again.
  // These are tuning bands, not caps: assess the complete package, including
  // stacked laws and the reversal of replaced policies. Anchors: .1 of GDP is
  // about EUR 200M; one withheld extra public pay is ~.25; a 10% cut of the
  // education budget (~EUR 5bn) ~.25; 5-10% of health (~EUR 9bn) .25-.40.
  // Service and pay ladders (generalitat_setpolicy; settled total of each level
  // vs level 0, cutting a step saves what restoring it costs): pay -2..+2
  // +.54/+.24/0/-.24/-.54; education -2..+2 +.54/+.24/0/-.24/-.54, -3
  // privatization replaces the -2 package with +1.20 (+.96 after the ruling),
  // +3 public-only stacks to -1.20; health -2..+2 +.66/+.30/0/-.30/-.66, -3
  // +1.44 (+1.20), +3 -1.44 (-1.38). Regional taxes are +-.24 per step.
  // Policies the opening enacts start partly settled (generalitat_setpolicy):
  // the -2.3 opening balance contains 75% of the education/health cuts and
  // none of the 2012 tax yield; repealing one refunds what it has paid.
  // Fiscal increments stop at settlement; the policy and other benefits remain.
  // Repeal reverses actual fiscal_applied once, including partially settled or
  // clipped adjustments. Reconfiguring an active law must reconcile its realized
  // cost, not merely overwrite targets after the fiscal window has ended.
  // Unbounded fiscal drift needs a deliberate ongoing investment/lifecycle;
  // a standing service cost alone does not justify a deficit worsening forever.
  // GDP: gdp_growth is a lasting effect (reforms: curriculum, tourism,
  // renewables), applied every month while the law is active. gdp_impulse is
  // the short-run effect of money going in or out: it applies only while a
  // finite fiscal law settles (ticks_active <= fiscal_ticks, same ramp), and a
  // repeal applies the opposite impulse, scaled by the share actually settled,
  // for one more window; size it as gdp_impulse ~ -k x 12 x the monthly surplus
  // target (so the GDP level moves ~k x settled total, ramp or not), k by what the
  // money buys: investment ~1.0, services/public pay ~.8, transfers ~.6,
  // taxes ~.4. A guide for consistency, not an engine rule.
  // Governments have no balance drift of their own: party colour only shifts
  // GDP (GEN/GOB_GDP_ABS, at most ~.3 each) and unemployment recovery (+/-5%
  // Generalitat, +/-10% Gobierno) as confidence/management; what a government
  // does to the economy comes from its policies and laws. The balance is the
  // total (interest included); its cycle (.1 x output gap + .1 x the gap 12
  // months earlier) is worth ~1.8 points between the 2014 trough (gap about
  // -9) and a closed gap, half of it a year late. Interest is a
  // bill on the whole debt stock at the year's effective rate (~.9 of GDP in
  // 2012-14, ~.3 from 2016 after the FLA refinancing), so every point of debt
  // a policy adds or saves costs or returns 1-3.6% of a point each year. Debt
  // is a ratio to nominal GDP: it grows by the deficit and shrinks by
  // debt x nominal growth, falling slowly even with small deficits. Monthly fiscal
  // noise accumulates (sigma=.05), so distinguish random outcomes from policy
  // yields when assessing balance.
  // | Modifier              | Feeds into                                      | Existing per-tick scale                                          | Minor action | Moderate law | Landmark law |
  // | --------------------- | ----------------------------------------------- | ---------------------------------------------------------------- | ------------ | ------------ | ------------ |
  // | gdp_growth            | gdp_target (then AR-blended, damped ~28-72%)    | noise σ=0.28; colour ≤±0.3 each; qe_strip=-0.4; indy_drag ≤-1.2  | ±0.05–0.15   | ±0.15–0.35   | ±0.35–0.8    |
  // | gdp_impulse           | gdp_target, only inside the fiscal window       | finite fiscal laws only; repeal mirrors the settled share once   | sizing rule  | below        |              |
  // | unemployment_recovery | LEVEL (points) held while active; repeal returns it | growth: recession up to 1.5/pt, recovery up to 2.25/pt (annual) | ±0.05–0.15   | ±0.15–0.4    | ±0.4–0.8     |
  // | welfare_index_growth  | LEVEL (points) of the welfare target            | closes 4% (cut) / 2% (rebuild) of the gap a month; colour ≤±3     | ±0.5–1.5     | ±1.5–4       | ±4–8         |
  // | generalitat_surplus   | FINITE TOTAL adjustment (see below)              | no party drift; cycle .1 x gap change + .1 x its change 12 months later; noise sigma=.05 | +/-.03-.10   | +/-.10-.30   | +/-.30-.80   |
  // | cat_spa_relations     | cat_spa_drift                                   | normal ±0.15; ART155 shock=-2.0; noise σ=0.6 cat_engine.js       | ±0.1–0.3     | ±0.3–0.8     | ±0.8–2.0     |
  // | independence_trust    | trust_drift                                     | normal +0.06; ART155 penalty=-1.8; noise σ=0.4 cat_engine.js     | ±0.1–0.3     | ±0.3–0.8     | ±0.8–1.8     |
  // | social_dissent_eq     | dissent equilibrium (eq), approached at 4%/tick | unemp_contrib up to ~70; welfare_contrib up to ~28 cat_engine.js | ±1–3         | ±3–8         | ±8–15        |
  //
  // ===========================================================================

  const VALID_TARGETS = new Set([
    "gdp_growth",
    "gdp_impulse",
    "unemployment_recovery",
    "welfare_index_growth",
    "social_dissent_eq",
    "generalitat_surplus",
    "cat_spa_relations",
    "independence_trust",
  ]);

  function registerLaw(Q, lawDef) {
    if (
      lawDef.fiscal_ticks != null &&
      (!Number.isInteger(lawDef.fiscal_ticks) || lawDef.fiscal_ticks < 1)
    ) {
      throw new Error("fiscal_ticks must be a positive integer");
    }
    Q.active_mods = Q.active_mods || {};
    // Replacing an opted-in policy must not discard its outstanding adjustment.
    if (
      Q.active_mods[lawDef.id]?.active &&
      Q.active_mods[lawDef.id].def.fiscal_ticks != null
    ) {
      deactivateLaw(Q, lawDef.id);
    }
    // A repealed law's pending growth reversal outlives its re-enactment, and
    // its current level carries over so the new entry is not counted twice.
    const pendingReversal = Q.active_mods[lawDef.id]?.gdp_reversal;
    const heldLevels = {};
    for (const key of LEVEL_TARGETS) {
      const held = Q.active_mods[lawDef.id]?.live_effect?.[key];
      if (held) heldLevels[key] = held;
    }
    Q.mod_log = Q.mod_log || [];
    Q.active_mods[lawDef.id] = {
      def: lawDef,
      active: true,
      hidden: false,
      ticks_active: 0,
      // live_effect is recomputed every tick by resolveMods(); UI reads this
      // to show "current contribution" per target without recalculating.
      live_effect: heldLevels,
    };
    if (pendingReversal)
      Q.active_mods[lawDef.id].gdp_reversal = pendingReversal;
    Q.mod_log.push({
      tick: `${Q.year}-${Q.month}`,
      id: lawDef.id,
      action: "enacted",
    });
  }

  function humanizeLawId(id) {
    return String(id || "")
      .replace(/_/g, " ")
      .replace(/\b\w/g, (letter) => letter.toUpperCase());
  }

  // A deactivated law remains visible unless the event explicitly hides it.
  // Display changes do not change the law's simulation targets.
  function deactivateLaw(Q, lawId, description, hide = false, colour) {
    if (!Q.active_mods || !Q.active_mods[lawId]) return;
    const entry = Q.active_mods[lawId];
    if (!entry.active) return;
    if (entry.def.fiscal_ticks != null) {
      // The growth impulse is mirrored for one more window: impulse and money
      // share the ramp, so the impulse delivered so far is impulse x
      // fiscal_applied / monthly surplus; the reversal spreads exactly that
      // over fiscal_ticks months. A still-pending reversal keeps only the
      // months it has left (ticks_left reads remain).
      const def = entry.def;
      const impulse = def.targets ? def.targets.gdp_impulse : undefined;
      const monthly = (def.targets && def.targets.generalitat_surplus) || 0;
      if (
        impulse &&
        monthly !== 0 &&
        Number.isFinite(entry.fiscal_applied) &&
        entry.fiscal_applied !== 0
      ) {
        const pending = entry.gdp_reversal;
        entry.gdp_reversal = {
          value:
            (-impulse * entry.fiscal_applied) / (monthly * def.fiscal_ticks) +
            (pending
              ? (pending.value * pending.ticks_left) / def.fiscal_ticks
              : 0),
          ticks_left: def.fiscal_ticks,
        };
      }
      // Policy reversal is immediate and exact; no second repayment timer.
      // Ordinary tick bounds apply on the next update, not to this reversal.
      Q.generalitat_surplus -= entry.fiscal_applied || 0;
      entry.fiscal_applied = 0;
      entry.live_effect.generalitat_surplus = 0;
    }
    entry.active = false;
    if (description !== undefined) entry.description = description;
    if (hide) entry.hidden = true;
    if (colour !== undefined) entry.colour = colour;
    Q.mod_log = Q.mod_log || [];
    Q.mod_log.push({
      tick: `${Q.year}-${Q.month}`,
      id: lawId,
      action: "deactivated",
    });
  }

  // Targets that are levels held while a law is active: mod() returns the
  // month's CHANGE of their sum (each call consumes it, so call it once per
  // economic month).
  const LEVEL_TARGETS = new Set(["unemployment_recovery"]);

  // Sums the live, ramp-scaled contribution of every active law for one
  // target key. Called from inside the tick formulas below.
  function mod(Q, targetKey) {
    if (!Q.active_mods) return 0;
    let total = 0;
    for (const id in Q.active_mods) {
      const entry = Q.active_mods[id];
      const def = entry.def;
      if (targetKey === "gdp_impulse") {
        // A growth impulse lives only while a finite fiscal law's money
        // settles; a repeal adds its pending reversal for one more window,
        // active or not.
        const impulse = def.targets ? def.targets.gdp_impulse : undefined;
        const reversal = entry.gdp_reversal ? entry.gdp_reversal.value : 0;
        if (impulse === undefined && !reversal) continue;
        const settling =
          entry.active &&
          impulse !== undefined &&
          def.fiscal_ticks != null &&
          entry.ticks_active <= def.fiscal_ticks;
        const ramp =
          def.ramp_ticks > 0
            ? clamp(entry.ticks_active / def.ramp_ticks, 0, 1)
            : 1;
        const contrib = (settling ? impulse * ramp : 0) + reversal;
        total += contrib;
        entry.live_effect.gdp_impulse = contrib;
        continue;
      }
      if (LEVEL_TARGETS.has(targetKey)) {
        // A level held while the law is active: return this month's change
        // of it. live_effect keeps the level now applied, so a repeal (or a
        // law gone inactive) gives back exactly what it holds.
        const raw = def.targets ? def.targets[targetKey] : undefined;
        const prev = entry.live_effect[targetKey] || 0;
        if (raw === undefined && !prev) continue;
        const scale =
          def.ramp_ticks > 0
            ? clamp(entry.ticks_active / def.ramp_ticks, 0, 1)
            : 1;
        const now = entry.active && raw !== undefined ? raw * scale : 0;
        entry.live_effect[targetKey] = now;
        total += now - prev;
        continue;
      }
      if (!entry.active) continue;
      const rawVal = def.targets ? def.targets[targetKey] : undefined;
      if (rawVal === undefined) continue;
      // Finite fiscal adjustments settle once, after ordinary surplus drift.
      if (targetKey === "generalitat_surplus" && def.fiscal_ticks != null)
        continue;

      const scale =
        def.ramp_ticks && def.ramp_ticks > 0
          ? clamp(entry.ticks_active / def.ramp_ticks, 0, 1)
          : 1.0;
      const contrib = rawVal * scale;
      total += contrib;
      entry.live_effect[targetKey] = contrib; // UI-readable snapshot
    }
    return total;
  }

  function applyFiscalAdjustments(Q) {
    for (const entry of Object.values(Q.active_mods || {})) {
      const def = entry.def;
      if (!entry.active || def.fiscal_ticks == null) continue;
      const scale =
        def.ramp_ticks > 0
          ? clamp(entry.ticks_active / def.ramp_ticks, 0, 1)
          : 1;
      const requested =
        entry.ticks_active <= def.fiscal_ticks
          ? (def.targets?.generalitat_surplus || 0) * scale
          : 0;
      const before = Q.generalitat_surplus;
      if (requested !== 0) {
        Q.generalitat_surplus = clamp(before + requested, -5, 2);
      }
      const applied = Q.generalitat_surplus - before;
      entry.fiscal_applied = (entry.fiscal_applied || 0) + applied;
      entry.live_effect.generalitat_surplus = applied;
    }
  }

  // Advances lifecycle bookkeeping once per tick: ticks_active, sunset expiry.
  // Call at the START of monthPasses(), before any formula reads mod(Q, ...).
  function advanceMods(Q) {
    if (!Q.active_mods) return;
    for (const id in Q.active_mods) {
      const entry = Q.active_mods[id];
      if (entry.active) {
        entry.ticks_active += 1;
        const exp = entry.def.expires;
        if (exp && exp.year != null && exp.month != null) {
          if (
            Q.year > exp.year ||
            (Q.year === exp.year && Q.month >= exp.month)
          ) {
            deactivateLaw(Q, id, undefined, true);
          }
        } else if (exp && exp.year != null && Q.year >= exp.year) {
          deactivateLaw(Q, id, undefined, true);
        }
      }
      // A repeal's growth reversal counts economic months, active or not
      // (after expiry, so a sunset this month counts this month too).
      if (entry.gdp_reversal) {
        if (entry.gdp_reversal.ticks_left === 0) delete entry.gdp_reversal;
        else entry.gdp_reversal.ticks_left -= 1;
      }
    }
  }

  // UI helper: hidden laws leave the current-government view. Iconless entries
  // are filtered by the UI; they still apply their simulation targets.
  function getLawsForUI(Q) {
    if (!Q.active_mods) return [];
    return Object.keys(Q.active_mods)
      .filter((id) => !Q.active_mods[id].hidden)
      .map((id) => {
        const entry = Q.active_mods[id];
        const def = entry.def;
        return {
          id,
          title: def.title || humanizeLawId(id),
          icon: def.icon,
          colour: entry.colour !== undefined ? entry.colour : def.colour,
          description:
            entry.description !== undefined
              ? entry.description
              : def.description,
          ticks_active: entry.ticks_active,
          effects: { ...entry.live_effect },
        };
      });
  }

  // --- ENGINE ---

  function updateParlamentDemographicPopulations(
    Q,
    previousUnemployment,
    newUnemployment,
  ) {
    const provinces = Q.parlament_constituencies || [];
    const deltaRate = newUnemployment - previousUnemployment;
    if (!Number.isFinite(deltaRate) || Math.abs(deltaRate) < 1e-9) return;

    const populationKey = (province, demographic) =>
      `parlament_${province}_${demographic}_pop`;
    const population = (province, demographic) => {
      const value = Number(Q[populationKey(province, demographic)]);
      return Number.isFinite(value) ? Math.max(0, value) : 0;
    };

    // Use the same employment pool as demographics_data/adjust_unemployment:
    // buss + ind + middle + unemployed. The live 2012 data has not been
    // rewritten to the separately adjusted Python initialization, so this is
    // intentionally a delta update rather than absolute-rate reconciliation.
    const flowPools = {};
    let nationalFlowPool = 0;
    for (const province of provinces) {
      const employed = PARLAMENT_EMPLOYMENT_DEMOS.reduce(
        (total, demographic) => total + population(province, demographic),
        0,
      );
      const unemployed = population(province, "unemployed");
      flowPools[province] = { employed, unemployed };
      nationalFlowPool += employed + unemployed;
    }
    if (nationalFlowPool <= 0) return;

    const nationalUnemploymentChange =
      (Math.abs(deltaRate) / 100) * nationalFlowPool;

    if (deltaRate > 0) {
      // Recession: job destruction is proportional to each province's
      // currently employed pool, without a provincial lag.
      const nationalEmployed = provinces.reduce(
        (total, province) => total + flowPools[province].employed,
        0,
      );
      if (nationalEmployed <= 0) return;

      const transferable = Math.min(
        nationalUnemploymentChange,
        nationalEmployed,
      );
      for (const province of provinces) {
        const provincialLoss =
          transferable * (flowPools[province].employed / nationalEmployed);
        let realizedLoss = 0;
        for (const demographic of PARLAMENT_EMPLOYMENT_DEMOS) {
          const key = populationKey(province, demographic);
          const loss = Math.min(
            provincialLoss * PARLAMENT_EMPLOYMENT_SHARES[demographic],
            population(province, demographic),
          );
          Q[key] = population(province, demographic) - loss;
          realizedLoss += loss;
        }
        const unemployedKey = populationKey(province, "unemployed");
        Q[unemployedKey] = population(province, "unemployed") + realizedLoss;
      }
      return;
    }

    // Recovery: each province's share is based on its unemployed pool and the
    // recovery lag from simulations/demographics.py, normalized nationally.
    const nationalUnemployed = provinces.reduce(
      (total, province) => total + flowPools[province].unemployed,
      0,
    );
    if (nationalUnemployed <= 0) return;

    const rawWeights = {};
    let weightTotal = 0;
    for (const province of provinces) {
      const weight =
        flowPools[province].unemployed *
        (PARLAMENT_RECOVERY_LAG[province] || 1);
      rawWeights[province] = weight;
      weightTotal += weight;
    }
    if (weightTotal <= 0) return;

    const transferable = Math.min(
      nationalUnemploymentChange,
      nationalUnemployed,
    );
    for (const province of provinces) {
      const provincialGain = Math.min(
        transferable * (rawWeights[province] / weightTotal),
        population(province, "unemployed"),
      );
      for (const demographic of PARLAMENT_EMPLOYMENT_DEMOS) {
        const key = populationKey(province, demographic);
        Q[key] =
          population(province, demographic) +
          provincialGain * PARLAMENT_EMPLOYMENT_SHARES[demographic];
      }
      const unemployedKey = populationKey(province, "unemployed");
      Q[unemployedKey] = population(province, "unemployed") - provincialGain;
    }
  }

  function advanceIndependenceTrustRegime(Q) {
    const previous = Q.independence_trust_regime;
    const regime = independenceGovernmentRegime(Q) || previous || "indy";
    let trust = Number.isFinite(Q.independence_trust)
      ? Q.independence_trust
      : 28;
    let reserve = Number.isFinite(Q.independence_trust_reserve)
      ? Q.independence_trust_reserve
      : trust;
    if (previous === "out") {
      // Trust is pinned at 0 out of office; event changes since the last tick
      // belong to the opposition-era reserve instead.
      reserve = clamp(reserve + trust, 0, 60);
      // Opposition never rebuilds trust by itself: it only erodes toward the
      // low opposition level (25) while a non-independence Generalitat governs.
      if (reserve > 25) reserve += 0.03 * (25 - reserve);
    }
    let rebase = false;
    if (regime === "out") {
      if (previous && previous !== "out") {
        reserve = clamp(trust, 0, 60);
        // Losing the Generalitat is a one-off betrayal moment: 1.5% of the CiU-family electorate and 0.5% of abstainers break for FNC (scaled by FNC reach).
        // A joint ERC list is charged only for its CiU half.
        if (Q.fnc_formed === true && Q.pxc_dissolved === true) {
          const provinces = Q.parlament_constituencies || [];
          const demographics = Q.parlament_demographics || [];
          const active = parlamentActiveParties(Q, provinces, demographics);
          for (const c of provinces)
            for (const d of demographics) {
              const carriers = parlamentFamilyCarriers(Q, c, d, active);
              if (carriers.fnc !== "fnc") continue;
              const cell = { constituencies: [c], demographics: [d] };
              const support = (p) =>
                Math.max(0, Number(Q[`${p}_parlament_${c}_${d}_support`]) || 0);
              const reach = fncReach(Q, c, d);
              const icr = carriers.icr;
              if (icr && icr !== "fnc") {
                const owners = carriers.il === icr ? 2 : 1;
                parlamentShift(Q, {
                  ...cell,
                  from: icr,
                  to: { fnc: (0.015 * reach * support(icr)) / owners },
                });
              }
              parlamentShift(Q, {
                ...cell,
                from: "abstain",
                to: { fnc: 0.005 * reach * support("abstain") },
              });
            }
        }
      }
      trust = 0;
      rebase = true;
    } else if (previous === "out") {
      Q.independence_trust_reserve = reserve;
      trust = recoveredIndependenceTrust(Q);
      if (regime === "mixed") trust = Math.max(15, 0.75 * trust);
      Q.independence_trust_honeymoon = 6;
      rebase = true;
    } else if (regime === "mixed" && previous === "indy") {
      trust = Math.max(15, 0.65 * trust);
      rebase = true;
    }
    Q.independence_trust = trust;
    Q.independence_trust_reserve = reserve;
    Q.independence_trust_regime = regime;
    Q.independence_trust_perceived = regime === "out" ? reserve : trust;
    if (rebase && Q.parlament_signal_baseline)
      Q.parlament_signal_baseline.independence_trust = trust;
    return regime;
  }

  // Macro responses shared by the Catalan series and the derived Spanish one
  // (step 7b), so both stay on the same formulas.
  // Monthly unemployment change caused by growth. A recession costs jobs at
  // full strength up to `full_below`, fading to `fades_to` of it at `at`: the
  // jobs left in a deep slump are the core ones (2009: GDP ~-4%, unemployment
  // 9 -> 16). `unemployment` is the rate before this month's change.
  const RECESSION_JOB_LOSS = {
    max: 1.5,
    full_below: 15,
    fades_to: 0.2,
    at: 25,
  };
  function unemploymentFromGrowth(gdp_m, recover, unemployment) {
    if (gdp_m >= 0) return -gdp_m * recover;
    const r = RECESSION_JOB_LOSS;
    return (
      -gdp_m *
      r.max *
      clamp((r.at - unemployment) / (r.at - r.full_below), r.fades_to, 1)
    );
  }
  // Social dissent equilibrium caused by unemployment and welfare:
  function dissentPressure(unemployment, welfare) {
    const unemp_contrib =
      unemployment > 20
        ? 30 + (unemployment - 20) * 2.5
        : Math.max(0, (unemployment - 10) * 3.0);
    return unemp_contrib + (100 - welfare) * 0.35;
  }

  // Static colour and local tables
  const GEN_MAP = {
    ciu: "CiU",
    cdc: "CDC_ERC",
    dl: "CDC_ERC",
    pdcat: "CDC_ERC",
    unio: "CiU",
    erc: "ERC",
    jxcat: "JxCat",
    junts: "JxCat",
    jxsi: "CDC_ERC",
    psc: "PSC",
    icv: "Comuns",
    csqp: "Comuns",
    cecp: "Comuns",
    ecp: "Comuns",
    cup: "CUP",
    art155: "ART155",
    cs: "Cs",
    pp: "Cs", // no PP Generalitat profile; closest unionist centre-right one
    player: "player",
  };

  // TODO Add Cs coalitions + Grand coalition PSOE-PP

  const GOB_MAP = {
    pp: "PP_min",
    psoe: "PSOE_min",
    podemos: "Podemos",
    up: "Podemos",
    sumar: "Podemos",
    iu: "Podemos",
    cs: "Cs",
  };

  const CAT_SPA_DRIFT = {
    "PP_min,CiU": -0.08,
    "PP_min,CDC_ERC": -0.35,
    "PP_min,ART155": 0.0,
    "PP_min,JxCat": -0.2,
    "PP_min,PSC": +0.05,
    "PP_min,ERC": -0.22,
    "PSOE_min,CiU": +0.12,
    "PSOE_min,CDC_ERC": +0.02,
    "PSOE_min,ART155": 0.0,
    "PSOE_min,JxCat": +0.18,
    "PSOE_min,PSC": +0.35,
    "PSOE_min,Comuns": +0.28,
    "PSOE_min,ERC": +0.22,
    "PSOE_min,CUP": -0.05,
    "Podemos,CUP": 0.0,
    "Podemos,ERC": +0.25,
    "Podemos,Comuns": +0.45,
    "Podemos,PSC": +0.35,
    "Podemos,JxCat": +0.05,
    "Podemos,CDC_ERC": 0.1,
  };

  // Party colour (GDP/unemployment tables) is only confidence and management:
  // what a government does to the economy comes from its own policies and laws.
  const GEN_GDP_ABS = {
    CiU: -0.2,
    CDC_ERC: -0.1,
    ART155: -0.3,
    JxCat: -0.15,
    PSC: 0.125,
    Comuns: 0.1,
    ERC: 0.025,
    CUP: -0.125,
    Cs: -0.05,
    player: 0.0,
  };

  const GOB_GDP_ABS = {
    PP_min: -0.3,
    PSOE_min: 0.225,
    Podemos: 0.3,
    Cs: 0.075,
  };

  const WELFARE_LEVEL_BY_GEN = {
    CiU: -2.5,
    CDC_ERC: -1,
    ART155: -3,
    JxCat: -0.5,
    PSC: 2,
    Comuns: 2.5,
    ERC: 1,
    CUP: 1.5,
    Cs: -0.5,
    player: 0.0,
  };

  const GEN_UNEMP_MOD = {
    CiU: 1.0,
    CDC_ERC: 0.9975,
    ART155: 0.95,
    JxCat: 0.9875,
    PSC: 1.04375,
    Comuns: 1.05,
    ERC: 1.025,
    CUP: 0.9625,
    Cs: 0.99375,
    player: 1.0,
  };

  const GOB_UNEMP_MOD = {
    PP_min: 0.9875,
    PSOE_min: 1.025,
    Podemos: 1.0375,
    Cs: 1.0125,
  };

  const GEN_DISSENT_MOD = {
    CiU: 4,
    CDC_ERC: 1,
    ART155: 8,
    JxCat: 2,
    PSC: -6,
    Comuns: -8,
    ERC: -3,
    CUP: -4,
    Cs: 5,
    player: 0,
  };

  const GOB_DISSENT_MOD = {
    PP_min: 6,
    PSOE_min: -5,
    Podemos: -8,
    Cs: 3,
  };

  const LOCAL_BCN_MATRICES = {
    BCN_MEAN_REVERSION_SPEED: 0.012,

    // Flat number per party. ICR parties (ciu/cdc/dl/jxcat/junts) all share the "ciu" key.
    BCN_BASELINE: {
      bcomu: 29.0,
      ciu: 12.5,
      erc: 11.0,
      psc: 16.5,
      cs: 13.5,
      cup: 7.0,
      pp: 10.5,
      primaries: 0.0,
    },

    // [d_im, d_it, d_sd, d_welfare, d_cat_spa, d_unemployment, podemos_pulse]
    BCN_SENSITIVITY: {
      bcomu: [0.02, 0.0, 0.22, -0.1, 0.0, 0.05, 0.1],
      ciu: [0.08, 0.15, -0.1, 0.05, 0.05, -0.05, -0.05],
      erc: [0.15, 0.15, 0.05, -0.05, 0.05, 0.05, 0.04],
      psc: [0.0, -0.15, -0.05, 0.18, -0.3, -0.05, -0.05],
      cs: [0.08, -0.05, -0.05, 0.05, -0.1, -0.05, -0.02],
      cup: [0.08, -0.1, 0.12, -0.1, -0.05, 0.1, 0.08],
      pp: [-0.12, -0.05, -0.05, 0.05, 0.2, -0.05, -0.04],
      primaries: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
  };
  const ENGINE_TABLES = {
    GEN_MAP,
    GOB_MAP,
    CAT_SPA_DRIFT,
    GEN_GDP_ABS,
    GOB_GDP_ABS,
    WELFARE_LEVEL_BY_GEN,
    GEN_UNEMP_MOD,
    GOB_UNEMP_MOD,
    GEN_DISSENT_MOD,
    GOB_DISSENT_MOD,
    LOCAL_BCN_MATRICES,
  };
  function engineTable(Q, name) {
    const table = ENGINE_TABLES[name];
    const override = Q.engine_table_overrides?.[name];
    if (!override) return table;
    const merged = { ...table };
    for (const [key, value] of Object.entries(override)) {
      const base = table[key];
      const nested =
        base && typeof base === "object" && value && typeof value === "object";
      merged[key] =
        nested && !Array.isArray(value) ? { ...base, ...value } : value;
    }
    return merged;
  }

  // Spain's structural unemployment gap over Catalonia, the value root.start
  // gives spa_unemp_offset; the rest of that offset is derived (step 7b).
  const SPA_UNEMP_STRUCTURAL_OFFSET = 5.0;
  // Madrid's welfare policy by gob_key: a level (points), bounded like the
  // Generalitat's colour, not a monthly push. The Spanish target gets all of
  // it, the Catalan target madrid_share of it (pensions, benefits and State
  // decrees reach Catalans too). PP_abs applies while the PP Gobierno holds an
  // absolute majority.
  const SPA_WELFARE_BY_GOB = {
    PP_abs: -4,
    PP_min: -1,
    PSOE_min: 1.5,
    Podemos: 3,
    Cs: -0.5,
  };
  // Welfare target (points) and the monthly share of the gap it closes: cuts
  // bite faster than rebuilding (user). base/unemp/unemp_ref are calibrated
  // on the recorded IRL-like and random batches.
  const WELFARE_TARGET = {
    base: 70,
    unemp: 0.8,
    unemp_ref: 10,
    madrid_share: 0.5,
    cut_rate: 0.04,
    rebuild_rate: 0.02,
  };
  // Podemos channeling relaxes toward a target set by Spanish dissent: a
  // logistic step from `floor` (calm Spain: Podemos keeps a core it channels)
  // to 1, halfway at the midpoint and ~90% of the way one width (x2.2) above.
  const PODEMOS_CHANNELING_DISSENT = { floor: 0.3, midpoint: 44.5, width: 4 };
  const PODEMOS_CHANNELING_RATE = 0.1;

  const PSOE_SOFT_LEADERS = ["Eduardo Madina", "Susana Díaz", "???"];
  const PSOE_SOFT_WINBACK = 0.8;

  const PSOE_INTERIM_WINBACK = 0.5;
  const PSOE_GOVERNMENT_WINBACK = 0.8;

  const CENTRE_PSOE_PULL = { soft_leader: 1.25, cs_collapse: 3 };
  const PP_CORRUPTION_TO_PSOE = { from: 52, span: 10, max: 0.4 };

  function monthPasses(Q) {
    // In Rubicon this tick runs weekly (post_event): politics moves every tick
    // (4x its monthly pace, by design), the economy once per calendar month, on
    // the month's first tick. The economy is the law lifecycle (ages, ramps,
    // finite fiscal settlement, sunsets), GDP, unemployment, balance and debt,
    // welfare and the derived Spanish macro. The month's first tick is the one
    // that finds no output-gap entry for the month yet (step 3 writes it).
    const runEconomy =
      !Q.rubicon ||
      !Number.isFinite(
        Q.output_gap_history?.[Q.year + "-" + String(Q.month).padStart(2, "0")],
      );
    // Advance policy-modifier lifecycle BEFORE any formula reads mod(Q, ...).
    if (runEconomy) advanceMods(Q);

    const PROVINCES = Q.parlament_constituencies;
    const DEMOS = Q.parlament_demographics;

    const prev_gdp = Q.gdp_growth;
    const prev_unemployment = Q.unemployment;
    const prev_welfare = Q.welfare_index;
    const prev_cat_spa = Q.cat_spa_relations;
    const prev_indy_mov = Q.independence_movement;
    // Government changes reset trust before it is observed as a vote signal.
    const trustRegime = advanceIndependenceTrustRegime(Q);
    const prev_indy_trust = Q.independence_trust;
    // Old saves have no prior observation. Start from their current signals,
    // then preserve subsequent event changes through normal save/restore.
    const observedMovement = Number.isFinite(
      Q.parlament_signal_baseline?.independence_movement,
    )
      ? Q.parlament_signal_baseline.independence_movement
      : prev_indy_mov;
    const observedTrust = Number.isFinite(
      Q.parlament_signal_baseline?.independence_trust,
    )
      ? Q.parlament_signal_baseline.independence_trust
      : prev_indy_trust;
    const prev_dissent = Q.social_dissent;
    const prev_surplus = Q.generalitat_surplus;
    // Capture old signals first so the monthly reaction is visible to voters.
    const politicalEffects = advancePoliticalEffects(Q);

    const gen_key = getGovKey(
      Q.cat_coalition,
      engineTable(Q, "GEN_MAP"),
      "CiU",
    );
    const gob_key = getGovKey(
      Q.spanish_coalition,
      engineTable(Q, "GOB_MAP"),
      "PP_min",
    );

    // 1. GDP GROWTH
    const struc =
      (Q.STRUCTURAL_GDP
        ? Q.STRUCTURAL_GDP[Q.year]
        : STRUCTURAL_GDP_DEFAULT[Q.year]) ?? 2.0; // ?? so a 0.0 year stays 0
    const gob_mod_gdp = engineTable(Q, "GOB_GDP_ABS")[gob_key] || 0;
    const gen_mod_gdp = engineTable(Q, "GEN_GDP_ABS")[gen_key] || 0;
    const spa_adj = (Q.cat_spa_relations - 38.0) * 0.015;
    const indy_drag =
      -Math.max(
        0,
        (Q.independence_movement - Q.independence_trust_perceived) / 100,
      ) * 1.2;

    const qe_strip =
      !Q.ecb_qe && (Q.year > 2015 || (Q.year === 2015 && Q.month >= 3))
        ? -0.4
        : 0.0;
    // Policy hook: lasting effects plus impulses while their money settles.
    const law_mod_gdp = mod(Q, "gdp_growth") + mod(Q, "gdp_impulse");
    const gdp_target =
      struc +
      gob_mod_gdp +
      gen_mod_gdp +
      spa_adj +
      indy_drag +
      qe_strip +
      law_mod_gdp;
    const ar = gen_key === "ART155" ? 0.6 : 0.72;
    if (runEconomy) {
      Q.gdp_growth =
        ar * Q.gdp_growth + (1 - ar) * gdp_target + gaussianRandom(Q, 0, 0.28);
      Q.gdp_growth = clamp(Q.gdp_growth, -9, 7);
      Q.gdp_growth_change = getArrowGoodUp(prev_gdp, Q.gdp_growth);
    }

    // 2. UNEMPLOYMENT
    const gdp_m = Q.gdp_growth / 12;
    // Growth absorbs more labour when unemployment is high, retaining at
    // least one fifth of its reference strength even near full employment.
    const recover =
      1.5 *
      clamp((Q.unemployment - 10) / 10, 0.2, 1.5) *
      (engineTable(Q, "GEN_UNEMP_MOD")[gen_key] || 1.0) *
      (engineTable(Q, "GOB_UNEMP_MOD")[gob_key] || 1.0);
    // Laws hold unemployment down by a level (points; positive lowers it):
    // this is the month's change of that level, consumed once per economic
    // month (a level, unlike a flow, needs no taper near zero).
    const law_unemp_effect = runEconomy ? mod(Q, "unemployment_recovery") : 0; // <-- policy hook
    const u_delta =
      unemploymentFromGrowth(gdp_m, recover, Q.unemployment) - law_unemp_effect;
    if (runEconomy) {
      Q.unemployment = clamp(Q.unemployment + u_delta, 0, 36);
      Q.unemployment_change = getArrowBadUp(prev_unemployment, Q.unemployment);
      updateParlamentDemographicPopulations(
        Q,
        prev_unemployment,
        Q.unemployment,
      );
    }

    // 3. SURPLUS & DEBT
    // generalitat_surplus is the TOTAL balance (interest included), the figure
    // IGAE publishes and the official deficit targets refer to:
    //   total = structural + CYCLE_OWN_ELASTICITY * output_gap
    //           + CYCLE_FIN_ELASTICITY * output_gap 12 months earlier - interest_bill
    //   interest_bill = r_eff(t) * public_debt  (% of GDP; EFFECTIVE_INTEREST_BY_YEAR)
    // The structural balance is not stored. Policy laws, finite fiscal
    // settlements and noise move it (there is no party drift); the cyclical and interest parts
    // are applied below as their monthly changes, so the opening -2.3 stays
    // the opening total and policy reversals keep subtracting exact amounts.
    // Debt is a ratio to nominal GDP (% of GDP). Each month:
    //   debt' = debt - total/12 - debt * n/(1+n)/12,  n = gdp_growth + deflator
    // so a zero balance with growing nominal GDP lowers the ratio. Because the
    // bill is charged on the whole stock, scene-made debt changes (borrowing,
    // repayment, Congreso relief) pay or save interest from the next tick, and
    // cheaper refinancing (FLA) improves the balance with the debt unchanged.
    //
    // Cycle. The output gap accumulates growth above potential and is pulled
    // weakly toward zero (GAP_PULL a month), the way real economies close it:
    //   output_gap(month) = output_gap(previous month) * (1 - GAP_PULL)
    //                       + (gdp_growth - POTENTIAL_GROWTH)/12
    // POTENTIAL_GROWTH 1.5 is a game-level trend potential, not the EC estimate
    // (AMECO potential growth for Spain is below 1.5 in every year 2012-19;
    // current vintage lower). With the pull, the recorded IRL-path growth gives
    // 2013/2016/2019 gaps of about -8.5/-3.8/+0.8 (AMECO -8.7/-1.9/+1.6).
    // The pre-game path seeded in root.start_menu is unchanged.
    // Two revenue channels (fitted on recorded IRL runs against IGAE 2013-19;
    // the data fix their sum at about .2-.25, not the split):
    // - own taxes and the spending ratio react in the same month: transfer and
    //   property taxes (ITP-AJD, inheritance) and nominal spending over GDP,
    //   net of financing-system revenue that is fixed in advance (OWN .1);
    // - financing-system revenue (IRPF/IVA/excise shares) is paid as advances
    //   set from the State's forecast, settled in July of t+2, so it follows
    //   the gap 12 calendar months later (FIN .1).
    // The gap history is kept per calendar month ("YYYY-MM"; 14 entries). The
    // economy runs once per calendar month in Rubicon (see runEconomy); any
    // other repeated tick in a month replaces the month's step, so the gap
    // still moves once per calendar month and the lag stays 12 calendar months.
    if (runEconomy) {
      const CYCLE_OWN_ELASTICITY = 0.1; // balance per point of the current gap
      const CYCLE_FIN_ELASTICITY = 0.1; // balance per point of the gap 12 months earlier
      const POTENTIAL_GROWTH = 1.5; // annual %, game-level trend
      const GAP_PULL = 0.01; // share of the gap closed each calendar month
      // Old saves have no gap: start it at zero, so the balance does not jump.
      const prev_gap = Number.isFinite(Q.output_gap) ? Q.output_gap : 0;
      const month_index = Q.year * 12 + Q.month - 1;
      const monthKey = (i) =>
        Math.floor(i / 12) + "-" + String((i % 12) + 1).padStart(2, "0");
      const gap_history =
        Q.output_gap_history && typeof Q.output_gap_history === "object"
          ? Q.output_gap_history
          : {};
      // Old saves (and any missing month) hold the current gap, so neither
      // channel jumps; a new game brings its pre-game path from root.start_menu.
      for (let i = month_index - 13; i < month_index; i++) {
        if (!Number.isFinite(gap_history[monthKey(i)])) {
          gap_history[monthKey(i)] = prev_gap;
        }
      }
      const this_month = monthKey(month_index);
      const same_month = Number.isFinite(gap_history[this_month]);
      // A later tick in the same month replaces the previous tick's step
      // (pull and growth made with prev_gdp) instead of adding another, so the
      // gap is pulled once per calendar month; scene-made shifts of the gap are
      // kept.
      const gap_base = same_month
        ? (prev_gap - (prev_gdp - POTENTIAL_GROWTH) / 12) / (1 - GAP_PULL)
        : prev_gap;
      Q.output_gap =
        gap_base * (1 - GAP_PULL) + (Q.gdp_growth - POTENTIAL_GROWTH) / 12;
      gap_history[this_month] = Q.output_gap;
      const lagged_gap = gap_history[monthKey(month_index - 12)];
      const prev_lagged_gap = same_month
        ? lagged_gap
        : gap_history[monthKey(month_index - 13)];
      const oldest_month = monthKey(month_index - 13);
      for (const key of Object.keys(gap_history)) {
        if (key < oldest_month || key > this_month) delete gap_history[key];
      }
      Q.output_gap_history = gap_history;
      const cyclical_change =
        CYCLE_OWN_ELASTICITY * (Q.output_gap - prev_gap) +
        CYCLE_FIN_ELASTICITY * (lagged_gap - prev_lagged_gap);

      const law_mod_surplus = mod(Q, "generalitat_surplus"); // <-- policy hook
      Q.generalitat_surplus = clamp(
        Q.generalitat_surplus +
          cyclical_change +
          law_mod_surplus +
          gaussianRandom(Q, 0, 0.05),
        -5,
        2,
      );
      applyFiscalAdjustments(Q);

      // Difficulty changes deficit financing pressure, independent of the player
      // party's cabinet role. Surplus repayments retain their full value.
      const debtDifficulty = clamp(Number(Q.difficulty) || 0, -1, 1);
      const deficit_flow =
        -(Q.generalitat_surplus / 12) *
        (Q.generalitat_surplus < 0 ? 1 + 0.2 * debtDifficulty : 1);
      const nominal_growth =
        (Q.gdp_growth +
          annualRateAt(GDP_DEFLATOR_BY_YEAR, 1.5, Q.year, Q.month)) /
        100;
      const nominal_dilution =
        (-Q.public_debt * nominal_growth) / (1 + nominal_growth) / 12;
      // Outside the FLA the maturing stock is refinanced at the market spread
      // for the current rating; fla_return clears fla_exit_month, and with it
      // the premium.
      const months_out =
        !Q.fla_active && Number.isFinite(Q.fla_exit_month)
          ? Math.max(0, Q.year * 12 + Q.month - Q.fla_exit_month)
          : 0;
      const market_share =
        1 - Math.pow(1 - MARKET_REFINANCING, months_out / 12);
      const market_spread =
        MARKET_SPREAD_BY_RATING[Q.debt_rating] ?? MARKET_SPREAD_JUNK;
      const interest_rate =
        (annualRateAt(EFFECTIVE_INTEREST_BY_YEAR, 1.0, Q.year, Q.month) +
          market_share * market_spread) /
        100;
      // A new game's first tick and old saves have no bill yet: price the
      // current stock at today's rate, so the balance does not jump.
      const prev_debt = Q.public_debt;
      const prev_bill = Number.isFinite(Q.interest_bill)
        ? Q.interest_bill
        : interest_rate * Q.public_debt;
      Q.public_debt = clamp(
        Q.public_debt + deficit_flow + nominal_dilution,
        0,
        80,
      );
      Q.public_debt_change = getArrowBadUp(prev_debt, Q.public_debt);
      // Interest is part of the total balance: charge the change in the bill.
      Q.interest_bill = interest_rate * Q.public_debt;
      Q.generalitat_surplus = clamp(
        Q.generalitat_surplus - (Q.interest_bill - prev_bill),
        -5,
        2,
      );
      Q.generalitat_surplus_change = getArrowGoodUp(
        prev_surplus,
        Q.generalitat_surplus,
      );
    }

    // 4. WELFARE
    // Welfare moves toward a moving target: base + the government's colour
    // level + law levels + part of Madrid's level - unemployment above a
    // reference. Cuts bite at cut_rate of the gap a month, rebuilding is
    // slower; scene shocks fade back toward the target the same way.
    const welfare_colour =
      (engineTable(Q, "WELFARE_LEVEL_BY_GEN") || {})[gen_key] || 0;
    const welfare_laws = mod(Q, "welfare_index_growth"); // <-- policy hook
    const madrid_welfare =
      gob_key === "PP_min" && Q.pp_congreso_s >= Q.congreso_s_majority
        ? SPA_WELFARE_BY_GOB.PP_abs
        : SPA_WELFARE_BY_GOB[gob_key] || 0;
    const welfare_target =
      WELFARE_TARGET.base +
      welfare_colour +
      welfare_laws +
      WELFARE_TARGET.madrid_share * madrid_welfare -
      WELFARE_TARGET.unemp *
        Math.max(0, Q.unemployment - WELFARE_TARGET.unemp_ref);
    const welfare_noise = runEconomy ? gaussianRandom(Q, 0, 0.2) : 0;
    if (runEconomy) {
      const rate =
        welfare_target < Q.welfare_index
          ? WELFARE_TARGET.cut_rate
          : WELFARE_TARGET.rebuild_rate;
      Q.welfare_index = clamp(
        Q.welfare_index +
          rate * (welfare_target - Q.welfare_index) +
          welfare_noise,
        20,
        100,
      );
    }

    // 5. CAT-SPA RELATIONS
    const CAT_SPA_POST155_FLOOR = 18.0;
    const CAT_SPA_POST155_RECOVERY_CAP = 0.08;

    function getCatSpaDrift(gob_key, gen_key) {
      const key = `${gob_key},${gen_key}`;
      const drift = engineTable(Q, "CAT_SPA_DRIFT")[key];
      if (drift !== undefined) return drift;
      if (gob_key === "PP_min") return -0.15;
      if (gob_key === "PSOE_min") return +0.1;
      if (gob_key === "Podemos") return +0.15;
      return -0.05;
    }

    let cat_spa_drift;
    if (gen_key === "ART155") {
      cat_spa_drift = -2.0;
    } else {
      cat_spa_drift = getCatSpaDrift(gob_key, gen_key);
      // Post-155 recovery cap
      if (
        Q.art155_ever &&
        Q.cat_spa_relations < CAT_SPA_POST155_FLOOR &&
        cat_spa_drift > 0
      ) {
        cat_spa_drift = Math.min(cat_spa_drift, CAT_SPA_POST155_RECOVERY_CAP);
      }
    }
    const law_mod_catspa = mod(Q, "cat_spa_relations"); // <-- policy hook
    Q.cat_spa_relations = clamp(
      Q.cat_spa_relations +
        cat_spa_drift +
        law_mod_catspa +
        gaussianRandom(Q, 0, 0.6),
      5,
      80,
    );

    // 6. INDEPENDENCE MOVEMENT & TRUST
    const imov_reversion = 0.035 * (52.0 - Q.independence_movement);
    const phase = (Q.month - 1) * ((2 * Math.PI) / 12);

    const AMPLITUDE_MOV_WEIGHT = 4.0;
    const AMPLITUDE_TRUST_WEIGHT = 0.5;

    const mov_norm = clamp((Q.independence_movement - 25) / (95 - 25), 0, 1);
    const trust_inv = clamp(
      1 - (Q.independence_trust_perceived - 15) / (60 - 15),
      0,
      1,
    );

    const seasonal_amplitude = clamp(
      1.0 +
        AMPLITUDE_MOV_WEIGHT *
          mov_norm *
          (AMPLITUDE_TRUST_WEIGHT + AMPLITUDE_TRUST_WEIGHT * trust_inv),
      1.0,
      4.5,
    );

    const seasonal = seasonal_amplitude * Math.cos(phase - (8 * Math.PI) / 6);
    Q.independence_movement = clamp(
      Q.independence_movement +
        imov_reversion +
        seasonal +
        gaussianRandom(Q, 0, 0.7),
      25,
      95,
    );

    const law_mod_trust = mod(Q, "independence_trust"); // <-- policy hook
    if (trustRegime === "out") {
      // No pro-independence government holds the trust being measured.
      Q.independence_trust = 0;
    } else {
      const honeymoon = (Q.independence_trust_honeymoon || 0) > 0 ? 0.35 : 0;
      if (honeymoon) Q.independence_trust_honeymoon -= 1;
      const trust_drift = 0.06 + honeymoon + law_mod_trust;
      Q.independence_trust = clamp(
        Q.independence_trust + trust_drift + gaussianRandom(Q, 0, 0.4),
        15,
        60,
      );
    }
    Q.independence_trust_perceived =
      trustRegime === "out"
        ? Q.independence_trust_reserve
        : Q.independence_trust;

    // 7. SOCIAL DISSENT
    const gob_mod_diss = engineTable(Q, "GOB_DISSENT_MOD")[gob_key] || 0;
    const gen_mod_diss = engineTable(Q, "GEN_DISSENT_MOD")[gen_key] || 0;
    const channeling_discount = (Q.podemos_channeling || 0) * 12.0;
    const law_mod_dissent_eq = mod(Q, "social_dissent_eq"); // <-- policy hook

    let eq =
      dissentPressure(Q.unemployment, Q.welfare_index) +
      gob_mod_diss +
      gen_mod_diss -
      channeling_discount +
      law_mod_dissent_eq;
    eq = clamp(eq, 15, 92);

    const gap = eq - Q.social_dissent;
    const dissent_rate = 0.04;
    Q.social_dissent = clamp(
      Q.social_dissent + dissent_rate * gap + gaussianRandom(Q, 0, 0.8),
      0,
      100,
    );

    // 7b. SPANISH MACRO = Catalan value + spa_*_offset. The offsets keep only
    // 20% of the Generalitat's own terms (GEN_* modifiers, Catalan laws,
    // Generalitat spending) and add Madrid's welfare policy; the conflict
    // terms (independence drag, cat_spa) reach Spain in full. GDP and dissent
    // offsets relax toward their target like their series; unemployment and
    // welfare offsets accumulate the monthly difference.
    const spa_before = {
      gdp: Q.spa_gdp_offset || 0,
      unemp: Q.spa_unemp_offset || 0,
      welfare: Q.spa_welfare_offset || 0,
      dissent: Q.spa_dissent_offset || 0,
    };
    // The economic offsets move with the economy; the dissent offset weekly.
    if (runEconomy) {
      Q.spa_gdp_offset =
        spa_before.gdp +
        (1 - ar) * (-0.8 * (gen_mod_gdp + law_mod_gdp) - spa_before.gdp);
      const gen_unemp_mod = engineTable(Q, "GEN_UNEMP_MOD")[gen_key] || 1.0;
      const spa_recover =
        (recover / gen_unemp_mod) * (1 + 0.2 * (gen_unemp_mod - 1));
      const spa_u_delta =
        unemploymentFromGrowth(
          (Q.gdp_growth + Q.spa_gdp_offset) / 12,
          spa_recover,
          prev_unemployment + spa_before.unemp,
        ) -
        0.2 * law_unemp_effect;
      Q.spa_unemp_offset =
        clamp(
          Q.unemployment + spa_before.unemp + spa_u_delta - u_delta,
          0,
          36,
        ) - Q.unemployment;
      // Spanish welfare follows the same rule toward its own target: 20% of
      // the Generalitat's levels plus all of Madrid's, and Spain's own
      // unemployment without its structural gap (as Spanish dissent reads
      // it), with the month's noise.
      const spa_cyclical_unemployment =
        Q.unemployment + Q.spa_unemp_offset - SPA_UNEMP_STRUCTURAL_OFFSET;
      const spa_welfare_target =
        WELFARE_TARGET.base +
        0.2 * (welfare_colour + welfare_laws) +
        madrid_welfare -
        WELFARE_TARGET.unemp *
          Math.max(0, spa_cyclical_unemployment - WELFARE_TARGET.unemp_ref);
      const spa_welfare_now = prev_welfare + spa_before.welfare;
      const spa_welfare_rate =
        spa_welfare_target < spa_welfare_now
          ? WELFARE_TARGET.cut_rate
          : WELFARE_TARGET.rebuild_rate;
      Q.spa_welfare_offset =
        clamp(
          spa_welfare_now +
            spa_welfare_rate * (spa_welfare_target - spa_welfare_now) +
            welfare_noise,
          20,
          100,
        ) - Q.welfare_index;
    }
    // Spain's structural unemployment gap stays out of the dissent target.
    const spa_dissent_target =
      -0.8 * (gen_mod_diss + law_mod_dissent_eq) +
      dissentPressure(
        Q.unemployment + Q.spa_unemp_offset - SPA_UNEMP_STRUCTURAL_OFFSET,
        Q.welfare_index + Q.spa_welfare_offset,
      ) -
      dissentPressure(Q.unemployment, Q.welfare_index);
    Q.spa_dissent_offset =
      spa_before.dissent +
      dissent_rate * (spa_dissent_target - spa_before.dissent);

    // Podemos channels Spain-wide discontent: channeling relaxes toward a
    // target set by the level of Spanish dissent.
    if (Q.podemos_surged) {
      const { floor, midpoint, width } = PODEMOS_CHANNELING_DISSENT;
      const dissent = Q.social_dissent + Q.spa_dissent_offset;
      const target =
        floor + (1 - floor) / (1 + Math.exp((midpoint - dissent) / width));
      const channeling = Q.podemos_channeling || 0;
      Q.podemos_channeling = clamp(
        channeling + PODEMOS_CHANNELING_RATE * (target - channeling),
        0,
        1,
      );
    }

    // --- VOTE ALLOCATION ---

    const d_vars = [
      (Q.independence_movement - observedMovement) *
        PARLAMENT_INDY_MOVEMENT_VOTE_RESPONSE,
      Q.independence_trust - observedTrust,
      0, // dissent handled nonlinearly
      0, // welfare handled nonlinearly
      0, // cat_spa handled nonlinearly
      Q.unemployment - prev_unemployment,
      Q.podemos_channeling || 0,
    ];

    const d_cat_spa = Q.cat_spa_relations - prev_cat_spa;

    const matrices = PARLAMENT_MATRICES;
    if (!matrices) return;
    advanceParlamentDisappointment(Q);

    const traceEnabled = Q.parlament_vote_trace_enabled === true;
    const responsibility = getParlamentResponsibility(Q);
    // Economic record: voters judge the Generalitat on welfare and
    // unemployment LEVELS. Each cabinet (keyed on its families, so renames
    // keep it) starts at 0 and settles toward the level target, so inherited
    // damage is blamed gradually; Parlament votes move with the record's change.
    const record_cabinet = [
      ...new Set(
        (Array.isArray(Q.cat_coalition) ? Q.cat_coalition : []).flatMap(
          (p) =>
            coalitionFamilies(Q, p) || [
              familyOf(p, Q.pdcat_split, Q.unio_split),
            ],
        ),
      ),
    ]
      .sort()
      .join("+");
    const record_before =
      Q.parlament_economic_record?.cabinet === record_cabinet &&
      Number.isFinite(Q.parlament_economic_record.value)
        ? Q.parlament_economic_record.value
        : 0;
    const record_target =
      Q.welfare_index -
      PARLAMENT_ECONOMIC_RECORD.welfare_ref -
      PARLAMENT_ECONOMIC_RECORD.unemp *
        (Q.unemployment - PARLAMENT_ECONOMIC_RECORD.unemp_ref);
    const d_record =
      PARLAMENT_ECONOMIC_RECORD.rate * (record_target - record_before);
    Q.parlament_economic_record = {
      cabinet: record_cabinet,
      value: record_before + d_record,
    };
    const activeParties = parlamentActiveParties(Q, PROVINCES, DEMOS);
    const ercProfile = ERC_ELECTORAL_PROFILES.get(Q.erc_leader);
    const ercMatrix = ercProfile?.matrix;
    const ercDriver = PARLAMENT_VOTE_DRIVERS.indexOf(ercMatrix?.driver);
    const IL = FAMILIES.indexOf("il");
    let traceTotalPopulation = 0;
    if (traceEnabled) {
      if (!Q.parlament_vote_trace) {
        Q.parlament_vote_trace = { ticks: 0, mechanisms: {} };
      }
      Q.parlament_vote_trace.ticks += 1;
      for (const prov of PROVINCES) {
        for (const demo of DEMOS) {
          const population = Number(Q[`parlament_${prov}_${demo}_pop`]);
          if (Number.isFinite(population) && population > 0) {
            traceTotalPopulation += population;
          }
        }
      }
    }

    // One opening national snapshot prevents province order from changing damping.
    const independenceShare = cardNationalIndependenceShare(Q);
    const recruitmentScale = independenceRecruitmentScale(independenceShare);
    const floorPressure = independenceFloorPressure(independenceShare);
    // Mirror of recruitment damping: departures from the bloc slow below 45%.
    const independenceLossScale = 1 / (1 + 4 * floorPressure * floorPressure);
    Q.parlament_unionist_threat = parlamentUnionistThreat(
      Q,
      independenceShare,
      trustRegime,
    );
    const csInOffice = ["cat_coalition", "cat_coalition_support"].some(
      (role) => Array.isArray(Q[role]) && Q[role].includes("cs"),
    );
    const disappointmentProfile = getParlamentDisappointmentProfile(Q);
    for (const prov of PROVINCES) {
      for (const demo of DEMOS) {
        const delta_vec = new Array(FAMILIES.length).fill(0);
        const namedDeltas = {};
        const cellPopulation = Number(Q[`parlament_${prov}_${demo}_pop`]);
        const traceWeight =
          traceEnabled && traceTotalPopulation > 0 && cellPopulation > 0
            ? cellPopulation / traceTotalPopulation
            : 0;
        const addFamilyDelta = (mechanism, familyOrIndex, amount) => {
          const index =
            typeof familyOrIndex === "number"
              ? familyOrIndex
              : FAMILIES.indexOf(familyOrIndex);
          const family = FAMILIES[index];
          if (!namedDeltas[mechanism]) namedDeltas[mechanism] = {};
          namedDeltas[mechanism][family] =
            (namedDeltas[mechanism][family] || 0) + amount;
        };

        const carriers = parlamentFamilyCarriers(Q, prov, demo, activeParties);

        // Matrix update
        const T_base = matrices.BASE_T;
        const T_demo = matrices._DELTA_T[demo] || [];
        const T_prov = matrices._DELTA_PROV[prov] || [];
        const ercScale =
          (ercMatrix?.scale ?? 1) +
          (ercMatrix?.demographics?.[demo] || 0) +
          (ercMatrix?.provinces?.[prov] || 0) +
          (COALITION_PARTIES.includes(carriers.il)
            ? ercMatrix?.shared || 0
            : 0);
        const ercOffset =
          ercMatrix?.targetOffset && ercEconomicTarget(ercProfile, prov, demo)
            ? ercMatrix.targetOffset
            : 0;

        for (let i = 0; i < FAMILIES.length; i++) {
          for (let j = 0; j < d_vars.length; j++) {
            const val =
              T_base[i][j] +
              (T_demo[i] ? T_demo[i][j] : 0) +
              (T_prov[i] ? T_prov[i][j] : 0);
            const coefficient =
              i === IL && j === ercDriver ? val * ercScale + ercOffset : val;
            const contribution = coefficient * d_vars[j];
            delta_vec[i] += contribution;
            recordParlamentVoteTrace(
              Q,
              `matrix.${PARLAMENT_VOTE_DRIVERS[j]}`,
              FAMILIES[i],
              contribution * traceWeight,
            );
          }
        }

        // Nonlinear Scaling
        const nl_d = parlament_NONLIN_DEMO_SCALE[demo];
        const nl_p = parlament_NONLIN_PROV_SCALE[prov];

        const support = Object.fromEntries(
          [...(Q.parties || []), "abstain"].map((party) => [
            party,
            Number(Q[`${party}_parlament_${prov}_${demo}_support`]) || 0,
          ]),
        );
        const transfers = buildParlamentResponsibilityTransfers(
          Q,
          {
            province: prov,
            demographic: demo,
            dRecord: d_record,
            scale: nl_d.welfare * nl_p.welfare,
          },
          carriers,
          responsibility,
        );
        transfers.push(
          ...buildBrokenBurdensTransfers(Q, {
            carriers,
            support,
            responsibility,
          }),
        );
        transfers.push(
          ...parlamentParticipation.buildParlamentParticipationTransfers(Q, {
            province: prov,
            demographic: demo,
            carriers,
            support,
            threat: Q.parlament_unionist_threat,
          }),
        );
        transfers.push(
          ...buildParlamentThreatTransfers(Q, {
            carriers,
            support,
            threat: Q.parlament_unionist_threat,
            floorPressure,
            csInOffice,
          }),
        );
        transfers.push(
          ...parlamentCompetition.buildParlamentCompetitionTransfers(Q, {
            dCatSpa: d_cat_spa,
            scaleCatSpa: nl_d.cat_spa * nl_p.cat_spa,
            threat: Q.parlament_unionist_threat,
            activeFederalLeft: carriers.fl,
            support: Object.fromEntries(
              ["ppc", "cs", "psc", "fl"].map((f) => [
                f,
                support[carriers[f]] || 0,
              ]),
            ),
          }),
        );

        const FL = FAMILIES.indexOf("fl");
        const PSC = FAMILIES.indexOf("psc");
        const ABS = FAMILIES.indexOf("abs");
        const CUP = FAMILIES.indexOf("cup");

        const activeFederalLeft = carriers.fl;
        transfers.push(
          ...buildParlamentCorruptionTransfers(Q, {
            carriers,
            responsibility,
            support,
          }),
        );
        transfers.push(
          ...buildParlamentDisappointmentTransfers(Q, {
            province: prov,
            demographic: demo,
            carriers,
            support,
            scale: nl_d.cup_trust * nl_p.cup_trust,
            disappointmentProfile,
          }),
        );
        const partyMultiplier =
          (federalLeftChannelMultiplier[activeFederalLeft] ?? 0.0) *
          parlamentCompetition.getFederalLeftLeadershipProfile(
            Q,
            activeFederalLeft,
          ).channeling;

        const channelScale = nl_d.channeling * nl_p.channeling;
        const indySqueeze =
          1 - 0.7 * clamp((Q.independence_movement - 55) / 30, 0, 1);

        const potentialFlow =
          0.05 * (Q.podemos_channeling || 0) * channelScale * partyMultiplier;

        const federalFlow = potentialFlow * indySqueeze;
        const squeezedFlow = potentialFlow * (1 - indySqueeze);

        addFamilyDelta("nonlinear.federal_left_channeling", FL, federalFlow);

        const assignedFlow = federalFlow + squeezedFlow * 0.8;
        addFamilyDelta(
          "nonlinear.federal_left_channeling",
          PSC,
          -assignedFlow * 0.3,
        );
        addFamilyDelta(
          "nonlinear.federal_left_channeling",
          ABS,
          -assignedFlow * 0.7,
        );

        const lowTrust = clamp(
          (38 -
            (Q.independence_trust_perceived ?? Q.independence_trust ?? 40)) /
            20,
          0,
          1,
        );
        const toCup = 0.15 + 0.35 * lowTrust;
        const toIl = 0.8 - toCup;

        addFamilyDelta(
          "nonlinear.federal_left_channeling",
          IL,
          squeezedFlow * toIl,
        );
        addFamilyDelta(
          "nonlinear.federal_left_channeling",
          CUP,
          squeezedFlow * toCup,
        );
        // The remaining 20% of squeezedFlow stays with PSC/abstention.

        // ── TRUST DISENGAGEMENT ──────────────────────────────────────────
        // Falling indytrust at high indymov → icr+il bleed into abs.
        // Signed: recovering trust re-engages them, so noise cannot ratchet.
        const TRUST_DISENGAGE_THRESHOLD = 60.0;
        const TRUST_DISENGAGE_COEFF = 0.08;
        if (
          Math.abs(d_vars[1]) > 1e-9 &&
          Q.independence_movement > TRUST_DISENGAGE_THRESHOLD
        ) {
          const indy_factor =
            (Q.independence_movement - TRUST_DISENGAGE_THRESHOLD) /
            (100.0 - TRUST_DISENGAGE_THRESHOLD);
          const abs_gain =
            -TRUST_DISENGAGE_COEFF *
            d_vars[1] *
            indy_factor *
            nl_d.cup_trust *
            nl_p.cup_trust;
          addFamilyDelta("nonlinear.trust_disengagement", "abs", abs_gain);
          addFamilyDelta(
            "nonlinear.trust_disengagement",
            "icr",
            -abs_gain * 0.55,
          );
          addFamilyDelta(
            "nonlinear.trust_disengagement",
            "il",
            -abs_gain * 0.45,
          );
        }

        // ── CUP TRUST EXTRA
        // Below indytrust=30, falling trust amplifies CUP gains at icr's expense
        const CUP_TRUST_THRESHOLD = 30.0;
        // Disappointment has more electoral traction in an active movement.
        // Retain the signed response: rebuilding trust can win voters back.
        const cupDisappointmentMomentum = clamp(
          (Q.independence_movement - 45) / 40,
          0,
          1,
        );
        const CUP_TRUST_EXTRA = 0.025 + 0.035 * cupDisappointmentMomentum;
        if (
          Math.abs(d_vars[1]) > 1e-9 &&
          Q.independence_trust < CUP_TRUST_THRESHOLD
        ) {
          const depth =
            (CUP_TRUST_THRESHOLD - Q.independence_trust) / CUP_TRUST_THRESHOLD;
          const extra_cup =
            -CUP_TRUST_EXTRA *
            d_vars[1] *
            depth *
            nl_d.cup_trust *
            nl_p.cup_trust;
          if (extra_cup > 0) {
            // Keep donor identities: a net-vector split would inadvertently
            // give ERC the same FNC affinity as the conservative electorate.
            for (const [from, share] of [
              ["icr", 0.7],
              ["il", 0.3],
            ]) {
              const split = splitParlamentDisappointmentGain(
                Q,
                from,
                extra_cup * share,
                disappointmentProfile,
                fncReach(Q, prov, demo),
              );
              for (const to of ["cup", "fnc"]) {
                if (split[to] > 0)
                  transfers.push({
                    from,
                    to,
                    amount: split[to],
                    mechanism:
                      to === "cup"
                        ? "nonlinear.cup_trust"
                        : "nonlinear.fnc_disappointment_diversion",
                  });
              }
            }
          } else {
            // Recovering trust can still win voters back at full strength.
            addFamilyDelta("nonlinear.cup_trust", "cup", extra_cup);
            addFamilyDelta("nonlinear.cup_trust", "icr", -extra_cup * 0.7);
            addFamilyDelta("nonlinear.cup_trust", "il", -extra_cup * 0.3);
          }
        }

        // ── ART155 BACKLASH
        // PPC and PSC supported 155 → penalized while gen=ART155
        if (gen_key === "ART155") {
          const punishment = 0.55;
          addFamilyDelta("nonlinear.art155", "ppc", -punishment * 0.4);
          addFamilyDelta("nonlinear.art155", "psc", -punishment * 0.6);
          addFamilyDelta("nonlinear.art155", "fl", punishment * 0.05);
          addFamilyDelta("nonlinear.art155", "il", punishment * 0.4);
          addFamilyDelta("nonlinear.art155", "icr", punishment * 0.4);
          addFamilyDelta("nonlinear.art155", "cup", punishment * 0.15);
        }

        // ── PSC RECOVERY
        // Post-Navarro PSC slowly recovers from abs+fl
        if (Q.psc_recovery_mult > 0) {
          addFamilyDelta(
            "nonlinear.psc_recovery",
            "psc",
            0.015 * Q.psc_recovery_mult,
          );
          addFamilyDelta(
            "nonlinear.psc_recovery",
            "abs",
            -0.015 * Q.psc_recovery_mult,
          );
        }

        // ── FNC FEEDING
        // Aka. post 2015 dissilusionment handling
        if (Q.fnc_formed === true && Q.pxc_dissolved === true) {
          const FNC = FAMILIES.indexOf("fnc");
          const ICR = FAMILIES.indexOf("icr");
          const PPC = FAMILIES.indexOf("ppc");
          const VOX = FAMILIES.indexOf("vox");
          const ABS = FAMILIES.indexOf("abs");

          const momentum = clamp((Q.independence_movement - 45) / 24, 0, 1);

          // Material/political dissatisfaction opens space, but cannot create an FNC surge on its own.
          const dissentFactor = clamp((Q.social_dissent - 40) / 32, 0, 1);

          // Only matters substantially once FNC begins to inhabit an independence-process political field.
          // Process distrust now uses accumulated frustration and a finite
          // mainstream donor pool. Keep this separate socioeconomic route.
          const fncPressure = dissentFactor * 0.35;

          if (fncPressure > 0) {
            const rawInflow = 0.03 * fncPressure * fncReach(Q, prov, demo);

            // Low momentum: Catalanist far-right challenger to PP/Vox.
            // High momentum: nationalist-process breakaway, above all from ICR
            // and an abstention pool already produced by process frustration.
            const ppcShare = 0.62 * (1 - momentum) + 0.1 * momentum;
            const voxShare = 0.23 * (1 - momentum) + 0.08 * momentum;
            const icrShare = 0.03 * (1 - momentum) + 0.5 * momentum;
            const absShare = 1 - ppcShare - voxShare - icrShare;

            // Vox cannot be a donor before it is live in this cell. Its share
            // returns to PP rather than reducing the total FNC inflow.
            const voxLive =
              Q.vox_active === true &&
              (Q[`vox_parlament_${prov}_${demo}_support`] || 0) > 0;

            const effectivePpcShare = ppcShare + (voxLive ? 0 : voxShare);
            const effectiveVoxShare = voxLive ? voxShare : 0;

            const fromPpc = rawInflow * effectivePpcShare;
            const fromVox = rawInflow * effectiveVoxShare;
            const fromIcr = rawInflow * icrShare;
            const fromAbs = rawInflow * absShare;

            addFamilyDelta("nonlinear.fnc_feeding", FNC, rawInflow);
            addFamilyDelta("nonlinear.fnc_feeding", PPC, -fromPpc);
            addFamilyDelta("nonlinear.fnc_feeding", VOX, -fromVox);
            addFamilyDelta("nonlinear.fnc_feeding", ICR, -fromIcr);
            addFamilyDelta("nonlinear.fnc_feeding", ABS, -fromAbs);
          }
        }

        // The remaining legacy named handlers define conserved small routes.
        // Expand their donor/recipient shares before settlement; the broad
        // matrix stays a distinct net-vector mechanism without invented edges.
        for (const [mechanism, deltas] of Object.entries(namedDeltas)) {
          const donors = Object.entries(deltas).filter(
            ([, value]) => value < 0,
          );
          const recipients = Object.entries(deltas).filter(
            ([, value]) => value > 0,
          );
          const loss = donors.reduce((n, [, value]) => n - value, 0);
          const gain = recipients.reduce((n, [, value]) => n + value, 0);
          if (Math.abs(loss - gain) > 1e-9)
            throw new Error(`Unbalanced Parlament route: ${mechanism}`);
          for (const [from, value] of donors) {
            for (const [to, share] of recipients) {
              transfers.push({
                mechanism,
                from,
                to,
                amount: (-value * share) / gain,
              });
            }
          }
        }
        // Settle explicit routes with bloc recruitment resistance; internal
        // switching, departures and tracked participation returns remain direct.
        applyParlamentTransfers(
          Q,
          prov,
          demo,
          delta_vec,
          transfers,
          traceWeight,
          carriers,
          recruitmentScale,
          independenceLossScale,
        );
      }
    }

    resetParlamentSignalBaseline(Q);

    updateLocalBarcelona(
      Q,
      prev_indy_mov,
      prev_indy_trust,
      prev_dissent,
      prev_welfare,
      prev_cat_spa,
      prev_unemployment,
    );

    // Spanish Congreso evolves off the same freshly-updated macro (step 7b).
    monthPassesCongreso(Q, spa_before);
    for (const { entry, strength } of politicalEffects) {
      applyEffectTransfers(Q, entry.def.transfers, strength);
      if (entry.age >= entry.def.duration)
        delete Q.political_effects[entry.def.id];
    }
  }

  // --- LOCAL BARCELONA TICK ---
  // ICR family for local BCN: ciu/cdc/dl/jxcat/junts/pdcat are one bloc.
  // jxsi is included as the united-list carrier (it borrows ciu's matrix profile
  // and only ever carries support when fielded via jxsi_in_local).
  // Only the currently active ICR party (the one with support > 0) receives
  // the delta. "ciu" is the canonical key for matrix lookups throughout.
  const BCN_ICR_PARTIES = new Set([
    "ciu",
    "cdc",
    "dl",
    "jxcat",
    "junts",
    "pdcat",
    "jxsi",
  ]);
  const BCN_ICR_CANONICAL = "ciu";

  function _bcnMatrixKey(party) {
    return BCN_ICR_PARTIES.has(party) ? BCN_ICR_CANONICAL : party;
  }

  // A "united" Barcelona list (jxsi/jxcat) only contests the city when its
  // *_united_local flag is set; which components it has folded in follows the
  // same parlament membership flags used everywhere else. Returns
  // { carrier, absorbs:[…] } for the active list, or null.
  function bcnUnitedCoalition(Q) {
    if (Q.jxsi_in_local && (Q.jxsi_local_barcelona_support || 0) > 0) {
      const absorbs = [];
      if (Q.erc_in_jxsi) absorbs.push("erc");
      if (Q.cup_in_jxsi) absorbs.push("cup");
      return { carrier: "jxsi", absorbs };
    }
    if (Q.jxcat_in_local && (Q.jxcat_local_barcelona_support || 0) > 0) {
      const absorbs = [];
      if (Q.erc_in_jxcat) absorbs.push("erc");
      if (Q.cup_in_jxcat) absorbs.push("cup");
      return { carrier: "jxcat", absorbs };
    }
    return null;
  }

  function updateLocalBarcelona(
    Q,
    prev_indy_mov,
    prev_indy_trust,
    prev_dissent,
    prev_welfare,
    prev_cat_spa,
    prev_unemployment,
  ) {
    const bcnMatrices = engineTable(Q, "LOCAL_BCN_MATRICES");
    if (!bcnMatrices) return;

    const BCN_PARTIES = Q.parties_bcn;
    const REVERSION = bcnMatrices.BCN_MEAN_REVERSION_SPEED || 0.012;

    const bcn_d = [
      Q.independence_movement - prev_indy_mov,
      Q.independence_trust - prev_indy_trust,
      Q.social_dissent - prev_dissent,
      Q.welfare_index - prev_welfare,
      Q.cat_spa_relations - prev_cat_spa,
      Q.unemployment - prev_unemployment,
      Q.podemos_channeling || 0,
    ];

    // Find the active ICR party (the one with support > 0)
    const icrCandidates = BCN_PARTIES.filter((p) => BCN_ICR_PARTIES.has(p));
    const activeIcr =
      icrCandidates.find((p) => (Q[`${p}_local_barcelona_support`] || 0) > 0) ??
      icrCandidates[0] ??
      null;

    // United Barcelona list: components folded into it at formation are held at
    // 0 here, and the carrier mean-reverts toward the SUM of their baselines.
    const united = bcnUnitedCoalition(Q);
    const bcnAbsorbed = united ? new Set(united.absorbs) : null;

    for (const party of BCN_PARTIES) {
      // Components folded into an active united list stay at 0 (their support was
      // merged into the carrier at formation); don't let mean-reversion revive them.
      if (bcnAbsorbed && bcnAbsorbed.has(party)) continue;
      // Skip inactive ICR parties — only the active one carries support
      if (BCN_ICR_PARTIES.has(party) && party !== activeIcr) continue;

      const matrixKey = _bcnMatrixKey(party);
      const key = `${party}_local_barcelona_support`;
      if (Q[key] === undefined) {
        Q[key] = bcnMatrices.BCN_BASELINE[matrixKey] || 0.0;
      }

      const sens =
        bcnMatrices.BCN_SENSITIVITY[matrixKey] || new Array(7).fill(0);
      let delta = 0;
      for (let i = 0; i < 7; i++) delta += sens[i] * bcn_d[i];

      // Post-2015 nonlinear surge: high IM amplifies established indy parties when
      // trust is healthy, and radical parties (CUP/primaries) when trust is low.
      if (Q.year > 2015 && Q.independence_movement > 60) {
        const imSurplus = (Q.independence_movement - 60) * 0.1;
        if (BCN_ICR_PARTIES.has(party) || party === "erc") {
          const trustFactor = clamp(
            ((Q.independence_trust_perceived ?? Q.independence_trust ?? 40) -
              25) /
              20,
            0,
            1,
          );
          const coeff = party === "erc" ? 0.35 : 0.22;
          delta += coeff * imSurplus * trustFactor;
        } else if (party === "cup" || party === "primaries") {
          const frustrationFactor = clamp(
            (38 -
              (Q.independence_trust_perceived ?? Q.independence_trust ?? 40)) /
              20,
            0,
            1,
          );
          delta += 0.18 * imSurplus * frustrationFactor;
        }
      }

      let baseline = bcnMatrices.BCN_BASELINE[matrixKey] || 0.0;
      // A united carrier reverts toward the combined baseline of its components,
      // so the merged list doesn't decay toward a single party's equilibrium.
      if (united && party === united.carrier) {
        for (const c of united.absorbs)
          baseline += bcnMatrices.BCN_BASELINE[_bcnMatrixKey(c)] || 0.0;
      }
      delta += REVERSION * (baseline - Q[key]);

      Q[key] = clamp(Q[key] + delta, 0.0, 100.0);
    }

    // Renormalise city-wide
    let total = 0;
    for (const party of BCN_PARTIES)
      total += Q[`${party}_local_barcelona_support`] || 0;
    if (total > 0) {
      for (const party of BCN_PARTIES) {
        const key = `${party}_local_barcelona_support`;
        Q[key] = (Q[key] / total) * 100.0;
      }
    }
  }

  // ===========================================================================
  // Spanish Congreso monthly engine.
  //
  // Ported from simulations/spa_vote_model.py (the calibrated reference), but
  // operates DIRECTLY on the in-game support keys (`{party}_congreso_{c}_support`)
  // defined in root.scene.dry — there is no separate "family" namespace.
  //
  // Behaviour mirrors monthPasses() in cat_engine.js: it runs once per month
  // (called from post_event.scene.dry AFTER the monthly engineTick), reads the
  // Catalan macro variables on Q, derives Spanish-level deltas, and evolves
  // every constituency's party support, renormalising to 100 (abstain included).
  //
  // Conventions that matter:
  //  - Abstention lives under the `abstain` key (abstain_congreso_{c}_support),
  //    NOT `abs` — matching the resolver in election_algorithm.scene.dry.
  //  - A party is ACTIVE in a constituency iff its support > 0. Formation scenes
  //    inject support to bring a party to life; folded coalition components are
  //    zeroed by their formation scene and then skipped here (so mean-reversion /
  //    noise can't zombie them back — the trap documented in design/LEARNINGS.md).
  //  - Coefficients attach by CANONICAL key (up→podemos, dl/jxsi/…→ciu, etc.).
  //  - Coalition carriers (up / nsuma / jxsi / jxcat) are resolved live: cross-
  //    party effects target whichever key currently carries that bloc's vote.
  // ===========================================================================

  const ABSTAIN = "abstain";
  const URBAN_CONSTITUENCIES = ["catalunya", "euskadi", "valencia", "balears"];

  // CiU-bloc keys, in priority order for "which list is live".
  const CONV_BLOC = ["jxsi", "jxcat", "junts", "pdcat", "dl", "cdc", "ciu"];

  // In-game key -> canonical coefficient key.
  const CANONICAL = {
    up: "podemos",
    sumar: "podemos",
    cdc: "ciu",
    dl: "ciu",
    pdcat: "ciu",
    jxsi: "ciu",
    jxcat: "ciu",
    junts: "ciu",
    amaiur: "ehbildu",
    nos: "bng",
  };

  // Per unit of each driver delta, how much the canonical family shifts.
  // Values carried over verbatim from spa_vote_model.py ECON_BASE_DEFAULT.
  const ECON = {
    //               g(gdp)  u(unemp) w(welfare) d(dissent)
    pp: { g: 0.06, u: -0.05, w: 0.03, d: -0.04 },
    psoe: { g: 0.06, u: -0.04, w: 0.04, d: -0.03 },
    psc: { g: 0.06, u: -0.04, w: 0.04, d: -0.03 }, // PSC mirrors PSOE econ
    podemos: { g: -0.04, u: 0.06, w: -0.04, d: 0.07 },
    cs: { g: -0.02, u: 0.03, w: -0.01, d: 0.02 },
    vox: { g: -0.01, u: 0.01, w: -0.01, d: 0.02 },
    iu: { g: -0.03, u: 0.04, w: -0.03, d: 0.05 },
    mpais: { g: -0.02, u: 0.03, w: -0.02, d: 0.04 },
    abstain: { g: -0.02, u: 0.02, w: -0.02, d: 0.03 },
    nsuma: { g: 0.05, u: -0.04, w: 0.03, d: -0.03 },
    upn: { g: 0.01, u: 0.0, w: 0.01, d: -0.01 },
    gbai: { g: 0.0, u: 0.01, w: -0.01, d: 0.02 },
    pnv: { g: 0.01, u: 0.0, w: 0.01, d: -0.01 },
    ehbildu: { g: -0.01, u: 0.01, w: -0.01, d: 0.01 },
    bng: { g: 0.0, u: 0.01, w: -0.01, d: 0.01 },
    compromis: { g: -0.02, u: 0.03, w: -0.02, d: 0.05 },
    mes: { g: -0.01, u: 0.02, w: -0.01, d: 0.04 },
    // Catalan independence space — driven by cat_spa, not national economics
    erc: { g: 0.0, u: 0.0, w: 0.0, d: 0.0 },
    ciu: { g: 0.0, u: 0.0, w: 0.0, d: 0.0 },
    cup: { g: 0.0, u: 0.0, w: 0.0, d: 0.0 },
    fr: { g: 0.0, u: 0.0, w: 0.0, d: 0.0 },
    // Rest minors — zero econ sensitivity, driven by reversion + noise
    cc: { g: 0.0, u: 0.0, w: 0.0, d: 0.0 },
    prc: { g: 0.0, u: 0.0, w: 0.0, d: 0.0 },
    te: { g: 0.0, u: 0.0, w: 0.0, d: 0.0 },
    fac: { g: 0.0, u: 0.0, w: 0.0, d: 0.0 },
    // UPyD — collapses over 2012-2015; mild econ, real action is the decay term
    upyd: { g: 0.02, u: -0.01, w: 0.01, d: -0.02 },
  };

  // Catalunya economic responses; successor lists use their canonical row.
  // These coefficients apply symmetrically to improving and worsening drivers.
  const ECON_CATALUNYA = {
    psoe: { g: 0.069, u: -0.046, w: 0.046, d: -0.0345 },
    psc: { g: 0.069, u: -0.046, w: 0.046, d: -0.0345 },
    podemos: { g: -0.046, u: 0.069, w: -0.046, d: 0.0805 },
  };

  // Minor "rest" regional parties: mean-revert toward a stable base instead of
  // following national trends.
  const MINOR_REST = new Set(["cc", "prc", "te", "fac"]);
  const MINOR_REST_TARGETS = { cc: 0.4, prc: 0.12, te: 0.08, fac: 0.4 };

  // sqrt(p(1-p)) at p=0.25 — the reference share at which step 4j's noise keeps
  // `noise_stdev` unchanged. Everything smaller gets proportionally less.
  const NOISE_REF_SD = Math.sqrt(0.25 * 0.75);

  // Named scalar constants (from spa_vote_model.py DEFAULTS).
  const P = {
    gov_gdp_boost: 0.041,
    corr_pp_cs_urban: 0.00075,
    corr_pp_cs_base: 0.00041,
    corr_pp_abs: 0.00031,
    corr_psoe_pod: 0.0007,
    corr_psoe_abs: 0.00031,
    cat_spa_indy: 0.02975,
    cat_spa_cs_cat: 0.03,
    cat_spa_pp_psoe: 0.041,
    cat_spa_cs_pod: 0.031,
    dom_momentum: 0.03,
    hold_decay: 0.0088,
    hold_recovery: 0.0051,
    noise_stdev: 0.164,
    minor_reversion_rate: 0.008,
    psoe_leadership_rate: 0.0123,
    pp_leadership_rate: 0.0155,
    upyd_decay_rate: 0.035, // UPyD bleed/tick → ~0 by 2015
  };

  // Local transfer rates move the same amount out of the donor and into
  // the recipient. Other constituencies continue to use the national rates.
  const CATALUNYA_RATES = {
    ...P,
    corr_psoe_pod: 0.000805,
    dom_momentum: 0.0345,
    psoe_leadership_rate: 0.014145,
    psoe_competition: [0.03, 0.02],
    indy_competition: [0.019, 0.024],
    ciu_attrition: 0.01,
    // Catalan dissent at which channeling keeps its Spain-wide strength.
    channeling_dissent: 55,
    // Borrowed votes: the Congreso independence share relaxes toward this
    // fraction of the Parlament one, closing this share of the gap monthly.
    borrowed_votes: [0.7, 0.03],
  };

  // Catalan Congreso turnout
  const CATALUNYA_TURNOUT = {
    base: 67,
    polarisation: 9,
    vox_full: 12,
    rate: 0.12,
    weights: {
      psoe: 1.3,
      psc: 1.3,
      podemos: 1.2,
      iu: 1.2,
      cs: 1.0,
      vox: 1.0,
      pp: 0.9,
      nsuma: 0.9,
      ciu: 0.7,
      erc: 0.7,
      cup: 0.6,
      fr: 0.6,
    },
  };

  const REGIONAL_RATES = {
    valencia: {
      ...P,
      centre_competition: [0.045, 0.06],
      corr_pp_abs: 0.0065,
      cat_spa_pp_psoe: 0.02,
      cat_spa_cs_pod: 0.02,
      gov_gdp_boost: 0.015,
      psoe_competition: [0.065, 0.045],
      competition: [["abstain", 0.03, 0.04]],
      economy: { pp: { g: 0.03, u: -0.025, w: 0.015, d: -0.08 } },
      government_response: { g: 0.03, u: -0.04, w: 0.025, d: -0.025 },
    },
    balears: {
      ...P,
      centre_competition: [0.048, 0.06],
      corr_pp_abs: 0.004,
      cat_spa_pp_psoe: 0.02,
      cat_spa_cs_pod: 0.02,
      gov_gdp_boost: 0.015,
      psoe_competition: [0.07, 0.05],
      competition: [["abstain", 0.025, 0.04]],
      economy: { pp: { g: 0.03, u: -0.025, w: 0.015, d: -0.08 } },
      government_response: { g: 0.03, u: -0.04, w: 0.025, d: -0.025 },
    },
    galicia: {
      ...P,
      centre_competition: [0.024, 0.06],
      corr_pp_abs: 0.0022,
      corr_pp_cs_base: 0.00025,
      cat_spa_cs_pod: 0.012,
      psoe_competition: [0.022, 0.022],
      competition: [
        ["bng", 0.08, 0.008],
        ["abstain", 0.01, 0.01],
      ],
      government_response: { g: 0.03, u: -0.04, w: 0.025, d: -0.025 },
    },
    rest: {
      ...P,
      centre_competition: [0.036, 0.06], // equilibrium Cs/PSOE 0.6
      corr_pp_abs: 0.0028,
      corr_pp_cs_base: 0.0015,
      cat_spa_pp_psoe: 0.02,
      cat_spa_cs_pod: 0.14,
      gov_gdp_boost: 0.015,
      psoe_competition: [0.04, 0.042],
      competition: [["iu", 0.02, 0.008]],
      economy: { pp: { g: 0.03, u: -0.025, w: 0.015, d: -0.08 } },
      government_response: { g: 0.03, u: -0.04, w: 0.025, d: -0.025 },
    },
    euskadi: {
      ...P,
      corr_pp_cs_urban: 0.00025,
      cat_spa_pp_psoe: 0.01,
      cat_spa_cs_pod: 0.004,
      competition: [
        ["bildu", 0.06, 0.025],
        ["pnv", 0.025, 0.02],
      ],
      psoe_competition: [0.028, 0.016],
      united_competition: [
        ["bildu", 0.14, 0.05],
        ["pnv", 0.1, 0.06],
      ],
    },
    navarra: {
      ...P,
      competition: [
        ["bildu", 0.07, 0.023],
        ["gbai", 0.05, 0.015],
      ],
      psoe_competition: [0.026, 0.017],
      conservative_competition: [0.01, 0.004],
      united_competition: [
        ["bildu", 0.09, 0.026],
        ["gbai", 0.3, 0.032, 0.18],
      ],
    },
  };

  // --- UTILS (congreso; gaussianRandom/clamp reused from the Parlament engine above) ---

  function sup(Q, p, c) {
    return Q[p + "_congreso_" + c + "_support"] || 0;
  }
  function setSup(Q, p, c, v) {
    Q[p + "_congreso_" + c + "_support"] = Math.max(0, v);
  }

  function coeffKey(p) {
    return CANONICAL[p] || p;
  }

  // Turnout target of the Catalunya constituency (% of the electorate).
  function catalanCongresoTurnoutTarget(Q) {
    const T = CATALUNYA_TURNOUT;
    const valid = 100 - sup(Q, ABSTAIN, "rest");
    const share = valid > 0 ? (100 * sup(Q, "vox", "rest")) / valid : 0;
    const threat = clamp(share / T.vox_full, 0, 1);
    return T.base + T.polarisation * threat;
  }

  // First key in `candidates` that is live (support > 0) in c, else fallback.
  function liveAmong(Q, c, candidates, fallback) {
    for (const p of candidates) if (sup(Q, p, c) > 0) return p;
    return fallback;
  }

  // Live in-game key carrying a given bloc's vote in constituency c.
  function ppKey(Q, c) {
    return liveAmong(Q, c, ["nsuma", "pp"], "pp");
  }
  function podKey(Q, c) {
    return liveAmong(Q, c, ["up", "podemos"], "podemos");
  }
  function psoeKey(Q, c) {
    if (c === "catalunya" && Q.psc_split) return "psc";
    return "psoe";
  }
  function convKey(Q, c) {
    return liveAmong(Q, c, CONV_BLOC, "ciu");
  }
  function ercKey(Q, c) {
    // ERC if it runs standalone, else its vote sits in the live CiU-bloc carrier
    return sup(Q, "erc", c) > 0 ? "erc" : convKey(Q, c);
  }

  function isIncumbent(canonical, Q) {
    const gob = Q.spanish_coalition || [];
    for (const party of gob) {
      const p = ("" + party).toLowerCase();
      if (canonical === "pp" && ["pp", "ppc", "nsuma"].includes(p)) return true;
      if (canonical === "nsuma" && ["nsuma", "pp"].includes(p)) return true;
      if (
        (canonical === "psoe" || canonical === "psc") &&
        ["psoe", "psc"].includes(p)
      )
        return true;
      if (
        canonical === "podemos" &&
        ["podemos", "up", "unidas_podemos"].includes(p)
      )
        return true;
      if (canonical === "iu" && ["iu", "unidas_podemos"].includes(p))
        return true;
      if (canonical === "cs" && p === "cs") return true;
      if (canonical === p) return true;
    }
    return false;
  }

  // Active parties (support > 0) in c, abstain included.
  function activeParties(Q, c) {
    const list = (Q["congreso_parties_" + c] || []).concat([ABSTAIN]);
    return list.filter((p) => sup(Q, p, c) > 0);
  }

  // --- DOMINANCE HOLDS (run once per month, before deltas) ---

  function updateHolds(Q, constituencies) {
    for (const c of constituencies) {
      if (c === "navarra") continue; // no clean bipartisan rivalry to track
      const ppS = sup(Q, ppKey(Q, c), c);
      const csS = sup(Q, "cs", c);

      const kPp = "pp_hold_" + c;
      Q[kPp] = Q[kPp] == null ? 1.0 : Q[kPp];
      Q[kPp] = clamp(
        Q[kPp] + (csS > ppS ? -P.hold_decay : P.hold_recovery),
        0,
        1,
      );

      if (Q.vox_active) {
        const voxS = sup(Q, "vox", c);
        const kV = "pp_vox_hold_" + c;
        Q[kV] = Q[kV] == null ? 1.0 : Q[kV];
        Q[kV] = clamp(
          Q[kV] + (voxS > ppS ? -P.hold_decay : P.hold_recovery),
          0,
          1,
        );
      }

      const psoeS = sup(Q, psoeKey(Q, c), c);
      const podS = sup(Q, podKey(Q, c), c);
      const kPs = "psoe_hold_" + c;
      Q[kPs] = Q[kPs] == null ? 1.0 : Q[kPs];
      Q[kPs] = clamp(
        Q[kPs] + (podS > psoeS ? -P.hold_decay : P.hold_recovery),
        0,
        1,
      );
    }
  }

  // --- MAIN MONTHLY TICK ---

  function monthPassesCongreso(Q, spa_before) {
    const constituencies = Q.congreso_constituencies;
    if (!constituencies) return;

    // 0. Make the ballot match the gate flags before anything else moves.
    reconcileCongresoLineup(Q);

    // 1. Spanish macro variables (Catalan values + offsets, see step 7b of
    // monthPasses) and their deltas since the last tick.
    const spa_gdp = Q.gdp_growth + (Q.spa_gdp_offset || 0);
    const spa_unemp = Q.unemployment + (Q.spa_unemp_offset || 0);
    const spa_welfare = Q.welfare_index + (Q.spa_welfare_offset || 0);
    const spa_dissent = Q.social_dissent + (Q.spa_dissent_offset || 0);

    const prev_gdp = Q._prev_spa_gdp == null ? spa_gdp : Q._prev_spa_gdp;
    const prev_unemp =
      Q._prev_spa_unemp == null ? spa_unemp : Q._prev_spa_unemp;
    const prev_welfare =
      Q._prev_spa_welfare == null ? spa_welfare : Q._prev_spa_welfare;
    const prev_dissent =
      Q._prev_spa_dissent == null ? spa_dissent : Q._prev_spa_dissent;
    const prev_cat_spa =
      Q._prev_spa_cat_spa == null ? Q.cat_spa_relations : Q._prev_spa_cat_spa;

    const spanishDeltas = {
      g: spa_gdp - prev_gdp,
      u: spa_unemp - prev_unemp,
      w: spa_welfare - prev_welfare,
      d: spa_dissent - prev_dissent,
    };
    // The Catalunya constituency reads the Catalan deltas: the same changes
    // without this month's offset moves.
    const catalanDeltas = {
      g: spanishDeltas.g - (Q.spa_gdp_offset || 0) + spa_before.gdp,
      u: spanishDeltas.u - (Q.spa_unemp_offset || 0) + spa_before.unemp,
      w: spanishDeltas.w - (Q.spa_welfare_offset || 0) + spa_before.welfare,
      d: spanishDeltas.d - (Q.spa_dissent_offset || 0) + spa_before.dissent,
    };
    const d_cat_spa = Q.cat_spa_relations - prev_cat_spa;

    Q._prev_spa_gdp = spa_gdp;
    Q._prev_spa_unemp = spa_unemp;
    Q._prev_spa_welfare = spa_welfare;
    Q._prev_spa_dissent = spa_dissent;
    Q._prev_spa_cat_spa = Q.cat_spa_relations;

    const channeling = Q.podemos_channeling || 0;
    const ercCongreso = ERC_ELECTORAL_PROFILES.get(Q.erc_leader)?.congreso;

    // 2. Passive corruption decay (decay rates are event-set).
    if (Q.corruption_pp != null) {
      Q.corruption_pp = clamp(
        Q.corruption_pp *
          (Q.corruption_pp_decay == null ? 1.0 : Q.corruption_pp_decay),
        0,
        100,
      );
    }
    if (Q.corruption_psoe != null) {
      Q.corruption_psoe = clamp(
        Q.corruption_psoe *
          (Q.corruption_psoe_decay == null ? 1.0 : Q.corruption_psoe_decay),
        0,
        100,
      );
    }
    const corr_pp = Q.corruption_pp || 0;
    const corr_psoe = Q.corruption_psoe || 0;

    // 3. Dominance holds.
    updateHolds(Q, constituencies);

    // 4. Per-constituency evolution.
    for (const c of constituencies) {
      const fams = activeParties(Q, c);
      if (fams.length === 0) continue;
      const urban = URBAN_CONSTITUENCIES.includes(c);
      const rates =
        c === "catalunya" ? CATALUNYA_RATES : REGIONAL_RATES[c] || P;
      const has = (p) => fams.includes(p);
      const ercBallot =
        c === "catalunya" && ercCongreso
          ? cardCoalitionCarrier(Q, "congreso", c, null, "erc")
          : null;
      const leadership = has(ercBallot) ? ercCongreso : null;

      const deltas = {};
      fams.forEach((p) => (deltas[p] = 0));
      // Unavailable endpoints leave the requested voters with their donor.
      // Keep each debit paired with its credit before normalization.
      const transfer = (from, to, amount) => {
        if (!has(from) || !has(to) || from === to) return;
        deltas[from] -= amount;
        deltas[to] += amount;
      };

      const ppF = ppKey(Q, c);
      const podF = podKey(Q, c);
      const psoeF = psoeKey(Q, c);
      const macro = c === "catalunya" ? catalanDeltas : spanishDeltas;

      // 4a. Base economic response + incumbent GDP boost.
      for (const p of fams) {
        const coeff =
          (rates.economy && rates.economy[coeffKey(p)]) ||
          (c === "catalunya" && ECON_CATALUNYA[coeffKey(p)]) ||
          ECON[coeffKey(p)];
        if (!coeff) continue;
        let d =
          coeff.g * macro.g +
          coeff.u * macro.u +
          coeff.w * macro.w +
          coeff.d * macro.d;
        if (macro.g > 0 && isIncumbent(coeffKey(p), Q)) {
          d += rates.gov_gdp_boost * macro.g;
        }
        deltas[p] += d;
      }

      // Government performance follows the current cabinet, not party identity.
      // Coalition members share the response; external supporters do not.
      if (rates.government_response && has(ABSTAIN)) {
        const government = fams.filter(
          (p) => p !== ABSTAIN && isIncumbent(coeffKey(p), Q),
        );
        const response = rates.government_response;
        const signal =
          response.g * macro.g +
          response.u * macro.u +
          response.w * macro.w +
          response.d * macro.d;
        if (government.length) {
          const total =
            signal > 0 ? Math.min(signal, sup(Q, ABSTAIN, c) * 0.05) : signal;
          for (const party of government) {
            if (total > 0) transfer(ABSTAIN, party, total / government.length);
            else
              transfer(
                party,
                ABSTAIN,
                Math.min(-total / government.length, sup(Q, party, c) * 0.05),
              );
          }
        }
      }

      // 4b. PP corruption bleed → CS + abstain (UPN takes it when run as rival),
      // and part to the PSOE once corruption passes PP_CORRUPTION_TO_PSOE.from.
      if (corr_pp > 0 && has(ppF)) {
        const { from, span, max } = PP_CORRUPTION_TO_PSOE;
        const psoeShare = has(psoeF)
          ? max * clamp((corr_pp - from) / span, 0, 1)
          : 0;
        const bleed_cs =
          corr_pp * (urban ? rates.corr_pp_cs_urban : rates.corr_pp_cs_base);
        const bleed_abs = corr_pp * rates.corr_pp_abs;
        transfer(ppF, psoeF, (bleed_cs + bleed_abs) * psoeShare);
        const to_cs = bleed_cs * (1 - psoeShare);
        const to_abs = bleed_abs * (1 - psoeShare);
        const upnRival = has("upn") && !Q.upn_in_pp;
        if (upnRival && has("cs")) {
          transfer(ppF, "upn", to_cs * 0.7);
          transfer(ppF, "cs", to_cs * 0.3);
        } else if (upnRival) {
          transfer(ppF, "upn", to_cs);
        } else {
          transfer(ppF, "cs", to_cs);
        }
        transfer(ppF, ABSTAIN, to_abs);
      }

      // 4c. PSOE corruption bleed → Podemos + abstain.
      if (corr_psoe > 0 && has(psoeF)) {
        const to_pod = corr_psoe * rates.corr_psoe_pod;
        const to_abs = corr_psoe * P.corr_psoe_abs;
        transfer(psoeF, podF, to_pod);
        transfer(psoeF, ABSTAIN, to_abs);
      }

      // 4d. cat_spa relations effects. Worsening relations move voters from
      // donor to recipient; improving relations move them back through the
      // same channels, so monthly noise cannot ratchet them.
      if (d_cat_spa !== 0) {
        const mag = Math.abs(d_cat_spa);
        const flow = (donor, recipient, amount) =>
          d_cat_spa < 0
            ? transfer(donor, recipient, amount)
            : transfer(recipient, donor, amount);
        if (c === "catalunya") {
          // Bloc damping applies both ways, so a round trip is reversible.
          const indy_gain =
            mag *
            P.cat_spa_indy *
            independenceRecruitmentScale(
              cardIndependenceShare(Q, "congreso", c, null, fams),
            );
          const cs_gain = mag * P.cat_spa_cs_cat;
          const ercF = leadership ? ercBallot : ercKey(Q, c);
          const convF = convKey(Q, c);
          const ercResponse =
            1 +
            (leadership?.confrontation || 0) +
            (ercBallot && ercBallot !== "erc" ? leadership?.shared || 0 : 0);
          for (const [donor, share] of [
            [ppF, 0.4],
            [psoeF, 0.6],
          ]) {
            flow(donor, ercF, indy_gain * 0.65 * share * ercResponse);
            flow(donor, convF, indy_gain * 0.35 * share);
            flow(donor, "cs", cs_gain * share);
          }
        } else if (c !== "navarra") {
          const pp_gain = mag * rates.cat_spa_pp_psoe;
          const cs_gain = mag * rates.cat_spa_cs_pod;
          flow(psoeF, ppF, pp_gain);
          flow(podF, "cs", cs_gain);
        }
      }

      if (leadership?.dialogue && d_cat_spa > 0) {
        const recruitment = independenceRecruitmentScale(
          cardIndependenceShare(Q, "congreso", c, null, fams),
        );
        transfer(
          psoeF,
          ercBallot,
          d_cat_spa * P.cat_spa_indy * leadership.dialogue * recruitment,
        );
      }
      if (leadership?.economy) {
        const { g, u, w } = ECON_CATALUNYA.psc;
        const rivals = [psoeF, podF].filter(has);
        const response =
          (g * macro.g + u * macro.u + w * macro.w) * leadership.economy;
        const recruitment =
          response > 0
            ? independenceRecruitmentScale(
                cardIndependenceShare(Q, "congreso", c, null, fams),
              )
            : 1;
        for (const rival of rivals) {
          const amount = (response * recruitment) / rivals.length;
          if (amount > 0) transfer(rival, ercBallot, amount);
          else transfer(ercBallot, rival, -amount);
        }
      }

      // 4e. Dominance momentum.
      const psoeHold = Q["psoe_hold_" + c] == null ? 1.0 : Q["psoe_hold_" + c];
      if (psoeHold < 1.0 && has(psoeF) && has(podF)) {
        const m = rates.dom_momentum * (1 - psoeHold);
        deltas[podF] += m;
        deltas[psoeF] -= m;
      }
      const ppHold = Q["pp_hold_" + c] == null ? 1.0 : Q["pp_hold_" + c];
      if (ppHold < 1.0 && has(ppF) && has("cs")) {
        const m = P.dom_momentum * (1 - ppHold);
        deltas["cs"] += m;
        deltas[ppF] -= m;
      }
      if (Q.vox_active) {
        const vH = Q["pp_vox_hold_" + c] == null ? 1.0 : Q["pp_vox_hold_" + c];
        if (vH < 1.0 && has(ppF) && has("vox")) {
          const m = P.dom_momentum * (1 - vH);
          deltas["vox"] += m;
          deltas[ppF] -= m;
        }
      }

      // 4f. Podemos channeling — organic PSOE⇄Podemos flow (cat_engine driven).
      if (has(podF) && has(psoeF)) {
        // In Catalunya, Catalan discontent strengthens En Comú Podem and a
        // well-performing Generalitat weakens it.
        const channel = rates.channeling_dissent
          ? (channeling * Q.social_dissent) / rates.channeling_dissent
          : channeling;
        // A larger Podemos/UP stock gives PSOE more voters to recruit back,
        // even while Podemos remains good at channeling discontent.
        const winBack =
          (Q.psoe_leader === "???"
            ? PSOE_INTERIM_WINBACK
            : PSOE_SOFT_LEADERS.includes(Q.psoe_leader)
              ? PSOE_SOFT_WINBACK
              : 1) *
          (Q.spanish_pm_party === "psoe" ? PSOE_GOVERNMENT_WINBACK : 1);
        const amount =
          channel * rates.psoe_competition[0] * sup(Q, psoeF, c) -
          rates.psoe_competition[1] * winBack * sup(Q, podF, c);
        let actual =
          amount > 0
            ? Math.min(amount, sup(Q, psoeF, c) * 0.05)
            : -Math.min(-amount, sup(Q, podF, c) * 0.05);
        actual = clamp(actual, -5.0, 5.0);
        deltas[podF] += actual;
        deltas[psoeF] -= actual;
      }

      // Regional competition is two-way: a larger Podemos electorate gives
      // regional parties more voters to recruit back.
      const regionalCompetition =
        (Q.iu_in_up && rates.united_competition) || rates.competition;
      if (regionalCompetition && has(podF)) {
        for (const [
          family,
          recruit,
          recover,
          cap = 0.05,
        ] of regionalCompetition) {
          const donor =
            family === "bildu"
              ? has("ehbildu")
                ? "ehbildu"
                : "amaiur"
              : family;
          if (!has(donor)) continue;
          const amount =
            channeling * recruit * sup(Q, donor, c) - recover * sup(Q, podF, c);
          if (amount > 0)
            transfer(donor, podF, Math.min(amount, sup(Q, donor, c) * cap));
          else transfer(podF, donor, Math.min(-amount, sup(Q, podF, c) * cap));
        }
      }

      if (rates.conservative_competition && has(psoeF)) {
        const conservative = has("upn") && !Q.upn_in_pp ? "upn" : ppF;
        if (has(conservative)) {
          const [recruit, recover] = rates.conservative_competition;
          const amount =
            recruit * sup(Q, psoeF, c) - recover * sup(Q, conservative, c);
          if (amount > 0)
            transfer(
              psoeF,
              conservative,
              Math.min(amount, sup(Q, psoeF, c) * 0.05),
            );
          else
            transfer(
              conservative,
              psoeF,
              Math.min(-amount, sup(Q, conservative, c) * 0.05),
            );
        }
      }
      // Centre competition: Cs and the PSOE trade voters both ways. Cs pulls
      // harder while relations with Catalonia are bad (as Vox pressure reads it).
      if (rates.centre_competition && has("cs") && has(psoeF)) {
        const [recruit, recover] = rates.centre_competition;
        const conflict = clamp((50 - Q.cat_spa_relations) / 45, 0, 1);
        const psoePull =
          (PSOE_SOFT_LEADERS.includes(Q.psoe_leader)
            ? CENTRE_PSOE_PULL.soft_leader
            : 1) *
          (Q.hidden_right_consolidation ? CENTRE_PSOE_PULL.cs_collapse : 1);
        const amount =
          (0.5 + 0.5 * conflict) * recruit * sup(Q, psoeF, c) -
          psoePull * recover * sup(Q, "cs", c);
        if (amount > 0)
          transfer(psoeF, "cs", Math.min(amount, sup(Q, psoeF, c) * 0.05));
        else transfer("cs", psoeF, Math.min(-amount, sup(Q, "cs", c) * 0.05));
      }
      // Catalan competition and accountability use live, separate ballots.
      if (rates.indy_competition) {
        const current = Q.parlament_current_ciu;
        const conv =
          current && CONV_BLOC.includes(current) && has(current)
            ? current
            : convKey(Q, c);
        const erc = "erc";
        if (has(conv) && has(erc) && conv !== erc) {
          const [recruit, recover] = rates.indy_competition;
          const amount = recruit * sup(Q, conv, c) - recover * sup(Q, erc, c);
          if (amount > 0)
            transfer(conv, erc, Math.min(amount, sup(Q, conv, c) * 0.05));
          else transfer(erc, conv, Math.min(-amount, sup(Q, erc, c) * 0.05));
        }
        if (has(conv) && has(ABSTAIN)) {
          const scandals = Math.max(0, Q.corruption_events_ciu || 0);
          const exposure = scandals / (1 + scandals);
          const responsibility = getParlamentResponsibility(Q).icr || 0;
          const dissatisfaction = clamp(
            ((Q.social_dissent || 0) - 40) / 40,
            0,
            1,
          );
          const pressure = exposure + responsibility * dissatisfaction;
          transfer(
            conv,
            ABSTAIN,
            Math.min(
              sup(Q, conv, c) * rates.ciu_attrition * pressure,
              sup(Q, conv, c) * 0.05,
            ),
          );
        }
      }

      // 4g. Leadership recovery — sustained monthly pull from abstain.
      const psoeLm = Q.psoe_leadership_mult || 0;
      if (psoeLm > 0 && has(psoeF) && has(ABSTAIN)) {
        const pull = Math.min(
          rates.psoe_leadership_rate * psoeLm,
          sup(Q, ABSTAIN, c) * 0.02,
        );
        deltas[psoeF] += pull;
        deltas[ABSTAIN] -= pull;
      }
      const ppLm = Q.pp_leadership_mult || 0;
      if (ppLm > 0 && has(ppF) && has(ABSTAIN)) {
        const pull = Math.min(
          P.pp_leadership_rate * ppLm,
          sup(Q, ABSTAIN, c) * 0.02,
        );
        deltas[ppF] += pull;
        deltas[ABSTAIN] -= pull;
      }

      // 4h. UPyD collapse — bleeds to CS (where present) and abstain.
      if (has("upyd")) {
        const dec = P.upyd_decay_rate * sup(Q, "upyd", c);
        const to_cs = has("cs") ? dec * 0.5 : 0;
        transfer("upyd", "cs", to_cs);
        if (has(ABSTAIN)) transfer("upyd", ABSTAIN, dec - to_cs);
        else transfer("upyd", "cs", dec - to_cs);
      }

      // 4i. Minor "rest" regional reversion.
      if (c === "rest") {
        for (const p of fams) {
          if (MINOR_REST.has(p)) {
            deltas[p] +=
              P.minor_reversion_rate *
              ((MINOR_REST_TARGETS[p] || 0) - sup(Q, p, c));
          }
        }
      }

      // Generalitat credibility also matters in the Catalan Congreso electorate.
      if (c === "catalunya") {
        // A stale joint-list residue must not take the serving successor's
        // responsibility. Prefer the current identity when live in this contest.
        const currentCiu = Q.parlament_current_ciu;
        const ciuCarrier =
          has(currentCiu) && sup(Q, currentCiu, c) > 0
            ? currentCiu
            : convKey(Q, c);
        const carriers = {
          icr: ciuCarrier,
          il: has("erc") && sup(Q, "erc", c) > 0 ? "erc" : ciuCarrier,
          cup: "cup",
          fl: podF,
          psc: psoeF,
          ppc: ppF,
          cs: "cs",
          vox: "vox",
          unio: "unio",
          pdcat: "pdcat",
          fnc: "fnc",
          abs: ABSTAIN,
        };
        for (const family of Object.keys(carriers))
          if (!has(carriers[family])) carriers[family] = null;
        const requests = buildBrokenBurdensTransfers(Q, {
          carriers,
          support: Object.fromEntries(fams.map((p) => [p, sup(Q, p, c)])),
        });
        const recruitmentScale = independenceRecruitmentScale(
          cardIndependenceShare(Q, "congreso", c, null, fams),
        );
        for (const request of requests) {
          const source = carriers[request.from];
          const destination = carriers[request.to];
          const amount =
            request.amount *
            (isIndependenceRecruitment(source, destination)
              ? recruitmentScale
              : 1);
          deltas[source] -= amount;
          deltas[destination] += amount;
        }

        // Borrowed votes: Congreso independence voters trade with PSC, the
        // Podemos carrier, pro rata, toward the Parlament share. Abstention is
        // the turnout rule's (below), so the two do not fight over it.
        const [ratio, rate] = rates.borrowed_votes;
        const indy = fams.filter((p) => CARD_INDEPENDENCE_PARTIES.has(p));
        const others = [psoeF, podF].filter(has);
        const total = (list) => list.reduce((sum, p) => sum + sup(Q, p, c), 0);
        const indyTotal = total(indy);
        const otherTotal = total(others);
        const valid = total(fams) - sup(Q, ABSTAIN, c);
        // Probes of the Congreso alone have no Parlament electorate to follow.
        if (Q.parlament_constituencies && indyTotal > 0 && otherTotal > 0) {
          const target =
            (ratio * cardNationalIndependenceShare(Q) * valid) / 100;
          const move = rate * (target - indyTotal);
          for (const other of others) {
            for (const party of indy) {
              const amount =
                (move * sup(Q, other, c) * sup(Q, party, c)) /
                (otherTotal * indyTotal);
              if (amount > 0) transfer(other, party, amount);
              else transfer(party, other, -amount);
            }
          }
        }

        // Turnout: abstention closes a share of its gap to the target each
        // month; PSC and the Podemos list mobilise better, independence
        // voters stay home more often.
        const T = CATALUNYA_TURNOUT;
        const turnoutMove =
          T.rate *
          (sup(Q, ABSTAIN, c) - (100 - catalanCongresoTurnoutTarget(Q)));
        const voters = fams.filter((p) => p !== ABSTAIN);
        const weight = (p) => T.weights[coeffKey(p)] ?? 1;
        const share = (p) =>
          turnoutMove > 0 ? sup(Q, p, c) * weight(p) : sup(Q, p, c) / weight(p);
        const shareTotal = voters.reduce((sum, p) => sum + share(p), 0);
        if (shareTotal > 0) {
          for (const p of voters) {
            const amount = (Math.abs(turnoutMove) * share(p)) / shareTotal;
            if (turnoutMove > 0) transfer(ABSTAIN, p, amount);
            else transfer(p, ABSTAIN, amount);
          }
        }
      }

      // 4j. Gaussian noise
      for (const p of fams) {
        const share = sup(Q, p, c) / 100;
        // Normalised so a 25%-share party keeps the original sigma
        const sd =
          (P.noise_stdev * Math.sqrt(Math.max(0, share * (1 - share)))) /
          NOISE_REF_SD;
        // Carried in a mean-reverting deviation, and only the CHANGE applied,
        // so noise cannot accumulate the way a random walk does. 0.03 ~= 33
        // months of memory; stationary spread is ~sd/sqrt(2*0.03).
        const devKey = "_noise_" + p + "_" + c;
        const prev = Q[devKey] || 0;
        const next = prev * 0.97 + gaussianRandom(Q, 0, sd);
        Q[devKey] = next;
        deltas[p] += next - prev;
      }

      // 4k. Apply deltas.
      for (const p of fams) setSup(Q, p, c, sup(Q, p, c) + deltas[p]);

      // 4l. Renormalize constituency to 100 (abstain included).
      let total = 0;
      for (const p of fams) total += sup(Q, p, c);
      if (total > 0) {
        for (const p of fams) setSup(Q, p, c, (sup(Q, p, c) / total) * 100);
      }
    }
  }

  // ===========================================================================
  // SUPPORT INJECTION HELPER (for formation / shock scenes)
  //
  // Mirrors the support_inject semantics from spa_economic_timeline.py: move
  // `delta` percentage points from `from` to `family` in constituency `c`
  // ('all' = every constituency where both keys are part of the lineup),
  // transferring at most 50% of the funding source's current support.
  //
  // `family`/`from` may be a literal in-game key (cs, vox, mes, …) OR a bloc
  // alias (pp / podemos / psoe / ciu), which resolves per-constituency to the
  // live carrier — so a scene can always write `'podemos'` and it lands on `up`
  // once Unidos Podemos exists, regardless of the player's timeline.
  //
  // Usage in a scene's on-arrival block:
  //   G.spaSupportInject(Q, 'cs', 'all', 9.0, 'pp');
  // ===========================================================================

  // Resolve a bloc-alias key to the live carrier in constituency c.
  function resolveBloc(Q, c, key) {
    switch (key) {
      case "pp":
        return ppKey(Q, c);
      case "podemos":
        return podKey(Q, c);
      case "psoe":
        return psoeKey(Q, c);
      case "ciu":
        return convKey(Q, c);
      default:
        return key;
    }
  }

  // ===========================================================================
  // CARD-SCALE SUPPORT TRANSFERS
  //
  // This is deliberately narrower than a general support mutation primitive.
  // Recurring cards use bounded persuasion/mobilisation transfers; formations,
  // mergers and successor operations keep their separate structural semantics.
  // The donor cap is a required call-site argument so content cannot conceal the
  // fact that one card may take at most half of a donor's current support.
  // ===========================================================================

  const CARD_TRANSFER_CONTESTS = new Set([
    "parlament",
    "congreso",
    "barcelona",
  ]);
  const CARD_CIU_PARTIES = [
    "jxsi",
    "jxcat",
    "junts",
    "pdcat",
    "dl",
    "cdc",
    "ciu",
  ];
  const CARD_FEDERAL_LEFT_PARTIES = ["ecp", "cecp", "csqp", "icv"];
  const CARD_INDEPENDENCE_PARTIES = new Set([
    "erc",
    "cup",
    "si",
    "ciu",
    "cdc",
    "dl",
    "pdcat",
    "jxsi",
    "jxcat",
    "junts",
    "fnc",
    "fr",
    "primaries",
  ]);

  function cardTransferError(message) {
    throw new Error("cardSupportTransfer: " + message);
  }

  function cardTransferList(value, known, label) {
    let selected;
    if (value === "all") selected = known.slice();
    else if (Array.isArray(value)) selected = value.slice();
    else if (typeof value === "string") selected = [value];
    else cardTransferError(label + ' must be a name, an array, or "all"');

    if (selected.length === 0)
      cardTransferError(label + " must select at least one value");
    const unique = [];
    for (const item of selected) {
      if (typeof item !== "string" || known.indexOf(item) === -1) {
        cardTransferError(
          "unknown " + label.replace(/s$/, "") + ' "' + item + '"',
        );
      }
      if (unique.indexOf(item) === -1) unique.push(item);
    }
    return unique;
  }

  function cardSupportKey(contest, party, constituency, demographic) {
    if (contest === "parlament") {
      return (
        party + "_parlament_" + constituency + "_" + demographic + "_support"
      );
    }
    if (contest === "congreso")
      return party + "_congreso_" + constituency + "_support";
    return party + "_local_barcelona_support";
  }

  function cardCellParties(Q, contest, constituency) {
    if (contest === "parlament") return (Q.parties || []).concat([ABSTAIN]);
    if (contest === "congreso")
      return (Q["congreso_parties_" + constituency] || []).concat([ABSTAIN]);
    return (Q.parties_bcn || []).slice();
  }

  function cardLiveAmong(Q, contest, constituency, demographic, candidates) {
    for (const party of candidates) {
      if (party === "jxsi" || party === "jxcat") {
        if (contest === "congreso" && !Q[party + "_in_congreso"]) continue;
        if (contest === "barcelona" && !Q[party + "_in_local"]) continue;
      }
      const key = cardSupportKey(contest, party, constituency, demographic);
      if (Number(Q[key]) > 0) return party;
    }
    return null;
  }

  function cardCoalitionCarrier(Q, contest, constituency, demographic, party) {
    const memberships =
      party === "erc"
        ? [
            ["jxsi", "erc_in_jxsi"],
            ["jxcat", "erc_in_jxcat"],
          ]
        : [
            ["jxsi", "cup_in_jxsi"],
            ["jxcat", "cup_in_jxcat"],
          ];
    for (const membership of memberships) {
      if (!Q[membership[1]]) continue;
      const carrier = membership[0];
      if (contest === "congreso" && !Q[carrier + "_in_congreso"]) continue;
      if (contest === "barcelona" && !Q[carrier + "_in_local"]) continue;
      const key = cardSupportKey(contest, carrier, constituency, demographic);
      if (Number(Q[key]) > 0) return carrier;
    }
    return party;
  }

  function resolveCardParty(Q, contest, constituency, demographic, requested) {
    if (typeof requested !== "string" || !requested)
      cardTransferError("to/from must be non-empty party names");

    if (requested === "erc" || requested === "cup") {
      return cardCoalitionCarrier(
        Q,
        contest,
        constituency,
        demographic,
        requested,
      );
    }

    if (requested === "ciu") {
      return (
        cardLiveAmong(
          Q,
          contest,
          constituency,
          demographic,
          contest === "parlament"
            ? [Q.parlament_current_ciu, ...CARD_CIU_PARTIES].filter(Boolean)
            : CARD_CIU_PARTIES,
        ) ||
        (contest === "parlament" ? Q.parlament_current_ciu : null) ||
        "ciu"
      );
    }

    if (requested === "federal_left" || requested === "fl") {
      if (contest === "congreso") {
        return (
          cardLiveAmong(Q, contest, constituency, null, [
            "sumar",
            "mpais",
            "up",
            "podemos",
            "iu",
          ]) || "iu"
        );
      }
      if (contest === "barcelona") {
        return (
          cardLiveAmong(Q, contest, null, null, ["bcomu", "icv"]) || "bcomu"
        );
      }
      return (
        cardLiveAmong(
          Q,
          contest,
          constituency,
          demographic,
          CARD_FEDERAL_LEFT_PARTIES,
        ) ||
        Q.parlament_current_icv ||
        "icv"
      );
    }

    if (requested === "podemos" && contest === "congreso")
      return podKey(Q, constituency);
    if (requested === "psoe") {
      if (contest === "congreso") return psoeKey(Q, constituency);
      return "psc";
    }
    if (requested === "pp" && contest === "parlament") return "ppc";
    return requested;
  }

  function cardIndependenceShare(
    Q,
    contest,
    constituency,
    demographic,
    lineup,
  ) {
    let total = 0;
    let independence = 0;
    for (const party of new Set(lineup)) {
      if (party === ABSTAIN) continue;
      const key = cardSupportKey(contest, party, constituency, demographic);
      const support = Q[key];
      if (
        typeof support !== "number" ||
        !Number.isFinite(support) ||
        support < 0
      ) {
        cardTransferError(key + " must hold finite, non-negative support");
      }
      total += support;
      if (CARD_INDEPENDENCE_PARTIES.has(party)) independence += support;
    }
    if (!(total > 0)) return 0;
    return (independence / total) * 100;
  }

  function isIndependenceRecruitment(from, to) {
    return (
      CARD_INDEPENDENCE_PARTIES.has(to) && !CARD_INDEPENDENCE_PARTIES.has(from)
    );
  }

  function independenceRecruitmentScale(validVoteShare) {
    const pressure = Math.max(0, validVoteShare - 35) / 15;
    return 1 / (1 + pressure * pressure);
  }

  function cardNationalIndependenceShare(Q) {
    let validVotes = 0;
    let independenceVotes = 0;
    // Read actual list support, once per list: coalition components must not
    // resolve back to their carrier and count that carrier a second time.
    const parties = Array.from(new Set(Q.parties || [])).filter(
      (party) => party !== ABSTAIN,
    );
    for (const constituency of Q.parlament_constituencies || []) {
      for (const demographic of Q.parlament_demographics || []) {
        const populationKey = `parlament_${constituency}_${demographic}_pop`;
        const population = Q[populationKey];
        if (
          typeof population !== "number" ||
          !Number.isFinite(population) ||
          population < 0
        )
          cardTransferError(
            populationKey + " must hold finite, non-negative population",
          );
        if (population === 0) continue;
        for (const party of parties) {
          const key = cardSupportKey(
            "parlament",
            party,
            constituency,
            demographic,
          );
          const support = Q[key];
          if (
            typeof support !== "number" ||
            !Number.isFinite(support) ||
            support < 0
          )
            cardTransferError(key + " must hold finite, non-negative support");
          const votes = (population * support) / 100;
          validVotes += votes;
          if (CARD_INDEPENDENCE_PARTIES.has(party)) independenceVotes += votes;
        }
      }
    }
    if (!(validVotes > 0))
      cardTransferError("national valid-vote pool has no support");
    return (independenceVotes / validVotes) * 100;
  }

  // Roadmap ambition, seat-weighted: none, agreement, open, unilateral.
  const INDEPENDENCE_ROADMAP_PUSH = [0, 0.15, 0.5, 1];
  const UNILATERAL_BY_DEFAULT = new Set(["fnc", "si", "primaries", "fr"]);
  function independenceRoadmapPush(Q, parties) {
    let seats = 0;
    let push = 0;
    for (const party of new Set(Array.isArray(parties) ? parties : [])) {
      if (!CARD_INDEPENDENCE_PARTIES.has(party)) continue;
      const partySeats = Math.max(0, Number(Q[party + "_parlament_s"]) || 0);
      if (!partySeats) continue;
      const raw = Number(Q[party + "_roadmap"]);
      const level = Number.isFinite(raw)
        ? clamp(Math.round(raw), 0, 3)
        : UNILATERAL_BY_DEFAULT.has(party)
          ? 3
          : 1;
      seats += partySeats;
      push += partySeats * INDEPENDENCE_ROADMAP_PUSH[level];
    }
    return { seats, push: seats > 0 ? push / seats : 0 };
  }

  // "out": a non-pro-independence party leads (or ART155); "mixed": a
  // pro-independence president governs with non-pro-independence partners.
  function independenceGovernmentRegime(Q) {
    const cabinet = Array.isArray(Q.cat_coalition) ? Q.cat_coalition : [];
    if (!cabinet.length) return null;
    const lead = cabinet.includes(Q.president_party)
      ? Q.president_party
      : cabinet[0];
    if (!CARD_INDEPENDENCE_PARTIES.has(lead)) return "out";
    return cabinet.some(
      (party) => party !== "unio" && !CARD_INDEPENDENCE_PARTIES.has(party),
    )
      ? "mixed"
      : "indy";
  }

  // Returning to office restores trust from the opposition-era reserve
  function recoveredIndependenceTrust(Q) {
    const reserve = Number.isFinite(Q.independence_trust_reserve)
      ? Q.independence_trust_reserve
      : 30;
    const bloc = independenceRoadmapPush(Q, Q.parties || []);
    const cabinet = independenceRoadmapPush(Q, Q.cat_coalition || []);
    const majority = Number(Q.parlament_s_majority) || 68;
    const trust =
      30 +
      0.35 * (reserve - 30) +
      clamp(0.25 * ((Q.independence_movement ?? 52) - 52), -5, 6) +
      clamp(0.5 * (bloc.seats - majority), -4, 6) +
      6 * (cabinet.push - 0.4) -
      (Q.broken_roadmap ? 8 : 0);
    return clamp(trust, 22, 55);
  }

  // Unionist mobilisation answers a credible threat: bloc strength, the
  // ambition of its roadmaps (governing roadmaps weigh most) and office.
  function parlamentUnionistThreat(Q, independenceShare, regime) {
    const strength = clamp((independenceShare - 38) / 14, 0, 1);
    const bloc = independenceRoadmapPush(Q, Q.parties || []).push;
    const cabinet = independenceRoadmapPush(Q, Q.cat_coalition || []);
    const push =
      regime === "out" || !cabinet.seats
        ? bloc
        : 0.4 * bloc + 0.6 * cabinet.push;
    const office = regime === "out" ? 0.35 : regime === "mixed" ? 0.7 : 1;
    return clamp(
      strength * strength * (3 - 2 * strength) * (0.25 + 0.75 * push) * office,
      0,
      1,
    );
  }

  // Bloc support has trouble falling below 45% of valid votes, and real
  // trouble near 35%: departures are damped, abstainers drift back.
  function independenceFloorPressure(independenceShare) {
    return clamp((45 - independenceShare) / 10, 0, 1);
  }

  // Collective role weights: adding a partner divides responsibility rather
  // than increasing the size of the shock. Strongest formal role wins overlaps.
  function getParlamentResponsibility(Q) {
    const result = {};
    for (const [key, weight] of [
      ["cat_coalition", 1],
      ["cat_coalition_support", 0.38],
      ["cat_coalition_abstain", 0.16],
    ]) {
      const families = [
        ...new Set(
          (Array.isArray(Q[key]) ? Q[key] : []).flatMap(
            (p) =>
              coalitionFamilies(Q, p) || [
                familyOf(p, Q.pdcat_split, Q.unio_split),
              ],
          ),
        ),
      ].filter(
        (f) => FAMILIES.includes(f) && f !== "abs" && result[f] === undefined,
      );
      for (const family of families) result[family] = weight / families.length;
    }
    return result;
  }

  // Source-specific alternatives are initial gameplay weights, not fitted
  // historical voter-transition estimates. Unavailable or responsible families
  // are excluded before normalization; each route remains separately visible.
  // Government accountability reads the cabinet's economic record: a target
  // of welfare above welfare_ref minus unemp × unemployment above unemp_ref
  // (points), approached at `rate` a tick from 0 for each new cabinet; each
  // point of record change moves `transfer` of the responsible families'
  // support (× the cell's welfare scale) to their routes.
  const PARLAMENT_ECONOMIC_RECORD = {
    welfare_ref: 65,
    unemp: 0.4,
    unemp_ref: 15,
    rate: 0.04,
    transfer: 0.18,
  };
  // CiU losses lean to ERC, and some of its Unió-type voters to PSC/Cs (user).
  const PARLAMENT_ACCOUNTABILITY_ROUTES = {
    icr: { abs: 0.34, il: 0.3, cup: 0.1, fl: 0.1, psc: 0.1, cs: 0.06 },
    il: { abs: 0.35, cup: 0.27, icr: 0.22, fl: 0.14, psc: 0.02 },
    cup: { abs: 0.4, il: 0.35, fl: 0.2, icr: 0.05 },
    psc: { abs: 0.32, fl: 0.36, cs: 0.2, il: 0.08, ppc: 0.04 },
    fl: { abs: 0.35, psc: 0.3, cup: 0.2, il: 0.15 },
    ppc: { abs: 0.3, cs: 0.52, psc: 0.13, vox: 0.05 },
    cs: { abs: 0.35, ppc: 0.4, psc: 0.2, vox: 0.05 },
    vox: { abs: 0.4, ppc: 0.4, cs: 0.2 },
    unio: { abs: 0.35, icr: 0.3, psc: 0.2, ppc: 0.15 },
    pdcat: { abs: 0.35, icr: 0.35, il: 0.2, psc: 0.1 },
    fnc: { abs: 0.45, icr: 0.25, cup: 0.2, ppc: 0.1 },
  };

  // Broken social commitments mostly demobilise pro-independence voters: the floor can bring abstainers back, while CUP is not fed further.
  const BROKEN_BURDENS_ROUTES = {
    icr: { abs: 0.75, cup: 0.08, psc: 0.07, il: 0.05, fl: 0.05 },
    il: { abs: 0.75, cup: 0.1, fl: 0.1, psc: 0.05 },
    cup: { abs: 0.8, il: 0.1, fl: 0.1 },
    pdcat: { abs: 0.75, icr: 0.15, psc: 0.1 },
    fnc: { abs: 0.8, cup: 0.1, ppc: 0.1 },
  };

  const INDEPENDENCE_FAMILIES = ["icr", "il", "cup", "pdcat", "fnc"];
  const CS_DEFLATION_ROUTES = { psc: 0.45, abs: 0.35, ppc: 0.12, vox: 0.08 };

  // Threat-side transfers: the bloc floor draws abstainers back in proportion to current bloc lists; Cs deflates without a threat and faster in office.
  function buildParlamentThreatTransfers(Q, context) {
    const { carriers, support } = context;
    const requests = [];
    const floor = clamp(context.floorPressure || 0, 0, 1);
    const abstention = Math.max(0, support[carriers.abs] || 0);
    if (floor > 0 && abstention > 0) {
      const lists = new Map();
      for (const family of INDEPENDENCE_FAMILIES) {
        const carrier = carriers[family];
        if (carrier && !lists.has(carrier)) lists.set(carrier, family);
      }
      const total = [...lists.keys()].reduce(
        (n, carrier) => n + Math.max(0, support[carrier] || 0),
        0,
      );
      const pool = abstention * 0.01 * floor * floor * (3 - 2 * floor);
      if (total > 0)
        for (const [carrier, family] of lists) {
          const amount = (pool * Math.max(0, support[carrier] || 0)) / total;
          if (amount > 0)
            requests.push({
              mechanism: "nonlinear.independence_floor",
              from: "abs",
              to: family,
              amount,
              returningAmount: amount,
            });
        }
    }
    const cs = Math.max(0, support[carriers.cs] || 0);
    const threat = Number.isFinite(context.threat)
      ? clamp(context.threat, 0, 1)
      : 0.45;
    const calm = clamp((0.45 - threat) / 0.45, 0, 1);
    const rate = 0.012 * calm + (context.csInOffice ? 0.025 : 0);
    if (cs > 0 && rate > 0) {
      const routes = Object.entries(CS_DEFLATION_ROUTES).filter(
        ([to]) => carriers[to] && carriers[to] !== carriers.cs,
      );
      const total = routes.reduce((n, [, share]) => n + share, 0);
      for (const [to, share] of routes)
        requests.push({
          mechanism: "nonlinear.cs_deflation",
          from: "cs",
          to,
          amount: (cs * rate * share) / total,
        });
    }
    return requests;
  }

  // Broken social commitments cost existing support, not just campaign appeal.
  // At full responsibility the base loss is 0.6% of current support per tick.
  // Sovereignty credibility can at most double it; each ingredient adds 0.5.
  // Role weights sum across a joint carrier, so merged ballots are not charged
  // once at full strength for every constituent party.
  function buildBrokenBurdensTransfers(Q, context) {
    if (!Q.burdens_broken) return [];
    const responsibility =
      context.responsibility || getParlamentResponsibility(Q);
    const { carriers, support } = context;
    const responsible = new Set(
      Object.keys(responsibility)
        .map((f) => carriers[f])
        .filter(Boolean),
    );
    const requests = [];
    for (const [from, weight] of Object.entries(responsibility)) {
      if (!carriers[from]) continue;
      const sovereignty = ["icr", "il", "cup", "pdcat", "fnc"].includes(from);
      const distrust = clamp(
        (40 - (Q.independence_trust_perceived ?? Q.independence_trust ?? 40)) /
          25,
        0,
        1,
      );
      const amplification = sovereignty
        ? 1 + (Q.broken_roadmap ? 0.5 : 0) + 0.5 * distrust
        : 1;
      const loss =
        Math.max(0, support[carriers[from]] || 0) *
        0.006 *
        weight *
        amplification;
      const alternatives = Object.entries(
        BROKEN_BURDENS_ROUTES[from] ||
          PARLAMENT_ACCOUNTABILITY_ROUTES[from] || { abs: 1 },
      ).filter(([to]) => carriers[to] && !responsible.has(carriers[to]));
      const total = alternatives.reduce((sum, [, share]) => sum + share, 0);
      for (const [to, share] of alternatives)
        requests.push({
          mechanism: "nonlinear.broken_burdens",
          from,
          to,
          amount: (loss * share) / total,
        });
    }
    return requests;
  }

  function buildParlamentResponsibilityTransfers(
    Q,
    context,
    knownCarriers,
    knownResponsibility,
  ) {
    const responsibility = knownResponsibility || getParlamentResponsibility(Q);
    const carriers =
      knownCarriers ||
      parlamentFamilyCarriers(Q, context.province, context.demographic);
    const responsibleCarriers = new Set(
      Object.keys(responsibility)
        .map((f) => carriers[f])
        .filter(Boolean),
    );
    // The tick's change of the cabinet's economic record (vote allocation).
    const signal = context.dRecord || 0;
    const ercProfile = ERC_ELECTORAL_PROFILES.get(Q.erc_leader);
    const ercEconomy =
      ercEconomicTarget(ercProfile, context.province, context.demographic) &&
      ercProfile.economy;
    const transfers = [];
    for (const [source, weight] of Object.entries(responsibility)) {
      if (!carriers[source]) continue;
      let response = signal;
      if (source === "il" && ercEconomy) {
        response += (ercEconomy.welfare || 0) * signal;
        if (ercEconomy.government && ercInGeneralitat(Q))
          response *= 1 + ercEconomy.government;
      }
      const magnitude =
        Math.abs(response) *
        PARLAMENT_ECONOMIC_RECORD.transfer *
        (context.scale ?? 1);
      if (!magnitude) continue;
      const routes = { ...PARLAMENT_ACCOUNTABILITY_ROUTES[source] };
      if (
        source === "il" &&
        ["Àngel Ros", "Montserrat Tura"].includes(Q.psc_leader)
      )
        routes.psc = 0.12;
      const available = Object.entries(routes).filter(
        ([to]) => carriers[to] && !responsibleCarriers.has(carriers[to]),
      );
      const total = available.reduce((n, [, share]) => n + share, 0);
      for (const [alternative, share] of available) {
        transfers.push({
          mechanism: "nonlinear.government_accountability",
          from: response < 0 ? source : alternative,
          to: response < 0 ? alternative : source,
          amount: (magnitude * weight * share) / total,
        });
      }
    }
    return transfers;
  }

  function cardSupportTransfer(Q, options) {
    if (!Q || typeof Q !== "object") cardTransferError("Q must be an object");
    if (!options || typeof options !== "object")
      cardTransferError("options must be an object");

    const contest = options.contest;
    if (!CARD_TRANSFER_CONTESTS.has(contest))
      cardTransferError('unknown contest "' + contest + '"');

    const amount = options.amount;
    if (typeof amount !== "number" || !Number.isFinite(amount) || amount < 0)
      cardTransferError("amount must be a finite, non-negative number");
    if (options.maxDonorFraction !== 0.5) {
      cardTransferError("maxDonorFraction must be explicitly set to 0.5");
    }
    if (options.to === options.from)
      cardTransferError("source and destination must be distinct parties");

    let constituencies;
    let demographics;
    if (contest === "parlament") {
      constituencies = cardTransferList(
        options.constituencies,
        Q.parlament_constituencies || [],
        "constituencies",
      );
      demographics = cardTransferList(
        options.demographics,
        Q.parlament_demographics || [],
        "demographics",
      );
    } else if (contest === "congreso") {
      constituencies = cardTransferList(
        options.constituencies,
        Q.congreso_constituencies || [],
        "constituencies",
      );
      if (options.demographics !== undefined)
        cardTransferError("demographics are only valid for Parlament");
      demographics = [null];
    } else {
      if (
        options.constituencies !== undefined ||
        options.demographics !== undefined
      ) {
        cardTransferError(
          "Barcelona transfers do not accept constituencies or demographics",
        );
      }
      constituencies = [null];
      demographics = [null];
    }

    // Validate and calculate every cell before mutating any of them. A typo in
    // one selector or a corrupt support value must never leave a partial effect.
    const transfers = [];
    let nationalIndependenceShare;
    for (const constituency of constituencies) {
      for (const demographic of demographics) {
        const lineup = cardCellParties(Q, contest, constituency);
        if (lineup.length === 0)
          cardTransferError("affected contest has no configured party lineup");

        const to = resolveCardParty(
          Q,
          contest,
          constituency,
          demographic,
          options.to,
        );
        const from = resolveCardParty(
          Q,
          contest,
          constituency,
          demographic,
          options.from,
        );
        if (lineup.indexOf(to) === -1)
          cardTransferError(
            'unknown party "' + options.to + '" in affected pool',
          );
        if (lineup.indexOf(from) === -1)
          cardTransferError(
            'unknown party "' + options.from + '" in affected pool',
          );
        // Distinct components of a united list can legitimately resolve to the
        // same live carrier. There is then no electorate-level movement in this
        // cell; other selected cells must still be validated before any mutate.
        if (to === from) continue;

        const toKey = cardSupportKey(contest, to, constituency, demographic);
        const fromKey = cardSupportKey(
          contest,
          from,
          constituency,
          demographic,
        );
        const toCurrent = Q[toKey];
        const fromCurrent = Q[fromKey];
        if (
          typeof toCurrent !== "number" ||
          !Number.isFinite(toCurrent) ||
          toCurrent < 0
        )
          cardTransferError(toKey + " must hold finite, non-negative support");
        if (
          typeof fromCurrent !== "number" ||
          !Number.isFinite(fromCurrent) ||
          fromCurrent < 0
        )
          cardTransferError(
            fromKey + " must hold finite, non-negative support",
          );

        let effectiveRequest = amount;
        if (isIndependenceRecruitment(from, to)) {
          // One pre-transfer national snapshot applies even to a locally
          // targeted card. Strongholds face no additional local saturation.
          if (
            contest === "parlament" &&
            nationalIndependenceShare === undefined
          )
            nationalIndependenceShare = cardNationalIndependenceShare(Q);
          const independenceShare =
            contest === "parlament"
              ? nationalIndependenceShare
              : cardIndependenceShare(
                  Q,
                  contest,
                  constituency,
                  demographic,
                  lineup,
                );
          effectiveRequest *= independenceRecruitmentScale(independenceShare);
        }

        let actual = Math.min(
          effectiveRequest,
          fromCurrent * options.maxDonorFraction,
        );
        if (!Number.isFinite(actual) || actual < 0)
          cardTransferError("calculated transfer is invalid");
        let diversion;
        if (
          contest === "parlament" &&
          to === "vox" &&
          Q.fnc_parlament_s > 0 &&
          lineup.includes("fnc")
        ) {
          let diverted = actual * 0.3;
          actual -= diverted;
          if (from !== "fnc") {
            const fncKey = cardSupportKey(
              contest,
              "fnc",
              constituency,
              demographic,
            );
            const fncCurrent = Q[fncKey];
            if (!Number.isFinite(fncCurrent) || fncCurrent < 0)
              cardTransferError(
                fncKey + " must hold finite, non-negative support",
              );
            if (isIndependenceRecruitment(from, "fnc")) {
              if (nationalIndependenceShare === undefined)
                nationalIndependenceShare = cardNationalIndependenceShare(Q);
              diverted *= independenceRecruitmentScale(
                nationalIndependenceShare,
              );
            }
            diversion = { key: fncKey, current: fncCurrent, amount: diverted };
          }
        }
        transfers.push({
          toKey,
          fromKey,
          toCurrent,
          fromCurrent,
          actual,
          diversion,
        });
      }
    }

    let totalTransferred = 0;
    for (const transfer of transfers) {
      const spent = transfer.actual + (transfer.diversion?.amount || 0);
      const nextFrom = transfer.fromCurrent - spent;
      const nextTo = transfer.toCurrent + transfer.actual;
      if (
        !Number.isFinite(nextFrom) ||
        !Number.isFinite(nextTo) ||
        nextFrom < 0 ||
        nextTo < 0
      ) {
        cardTransferError("transfer would create invalid support");
      }
      Q[transfer.fromKey] = nextFrom;
      Q[transfer.toKey] = nextTo;
      if (transfer.diversion)
        Q[transfer.diversion.key] =
          transfer.diversion.current + transfer.diversion.amount;
      totalTransferred += spent;
    }
    return totalTransferred;
  }

  // ===========================================================================
  // SCRIPTED PARLAMENT SHIFTS
  //
  // Authored one-off moves (event outcomes, coalition fallout, law reactions)
  // in percentage points, from ONE donor to one or more recipients:
  //
  //   G.parlamentShift(Q, { from: "erc", to: { ciu: 1, cup: 0.25 },
  //                         constituencies: ["tarragona"], demographics: ["rural"] });
  //
  // Unlike cardSupportTransfer this is literal: no alias resolution, no
  // recruitment damping, no 50% donor cap — it reproduces the flat `+=`/`-=`
  // pairs it replaces, except that it conserves support. A donor holding less
  // than requested gives what it has, split pro rata; it never goes negative.
  // Recipients off the ballot (or equal to the donor) are skipped and their
  // share stays with the donor; a donor off the ballot is a no-op. Every cell
  // is validated before any is written. Returns the total moved.
  // ===========================================================================
  function parlamentShiftError(message) {
    throw new Error("parlamentShift: " + message);
  }

  function parlamentShiftList(value, known, label) {
    if (value === undefined || value === "all") return known.slice();
    const selected = Array.isArray(value) ? value : [value];
    for (const item of selected)
      if (known.indexOf(item) === -1)
        parlamentShiftError("unknown " + label + ' "' + item + '"');
    return Array.from(new Set(selected));
  }

  function parlamentShift(Q, options) {
    const from = options && options.from;
    const to = options && options.to;
    if (!to || typeof to !== "object")
      parlamentShiftError("to must map recipients to amounts");
    for (const [party, amount] of Object.entries(to))
      if (typeof amount !== "number" || !Number.isFinite(amount) || amount < 0)
        parlamentShiftError(
          'amount for "' + party + '" must be finite and non-negative',
        );
    const constituencies = parlamentShiftList(
      options.constituencies,
      Q.parlament_constituencies || [],
      "constituency",
    );
    const demographics = parlamentShiftList(
      options.demographics,
      Q.parlament_demographics || [],
      "demographic",
    );
    const ballot = cardCellParties(Q, "parlament");
    if (ballot.indexOf(from) === -1) return 0;
    const recipients = Object.entries(to).filter(
      ([party, amount]) =>
        amount > 0 && party !== from && ballot.indexOf(party) !== -1,
    );
    const requested = recipients.reduce((n, [, amount]) => n + amount, 0);
    if (!(requested > 0)) return 0;

    const valid = (key) => {
      const value = Q[key];
      if (typeof value !== "number" || !Number.isFinite(value) || value < 0)
        parlamentShiftError(key + " must hold finite, non-negative support");
      return value;
    };
    const writes = [];
    for (const c of constituencies)
      for (const d of demographics) {
        const fromKey = cardSupportKey("parlament", from, c, d);
        const available = valid(fromKey);
        const scale = Math.min(1, available / requested);
        const cell = { fromKey, next: available - requested * scale, to: [] };
        for (const [party, amount] of recipients) {
          const key = cardSupportKey("parlament", party, c, d);
          cell.to.push([key, valid(key) + amount * scale]);
        }
        writes.push(cell);
      }

    let moved = 0;
    for (const cell of writes) {
      moved += Q[cell.fromKey] - Math.max(0, cell.next);
      Q[cell.fromKey] = Math.max(0, cell.next);
      for (const [key, value] of cell.to) Q[key] = value;
    }
    return moved;
  }

  // Saved, finite-lived public reactions. Funding/policy changes stay authored
  // in scenes; this owns only the immediate shock and its fading monthly pressure.
  const EFFECT_TARGETS = new Set([
    "independence_movement",
    "independence_trust",
    "social_dissent",
    "cat_spa_relations",
  ]);

  function applyEffectChanges(Q, changes, strength) {
    for (const [key, amount] of Object.entries(changes))
      Q[key] = clamp(Q[key] + amount * strength, 0, 100);
  }

  function applyEffectTransfers(Q, transfers, strength) {
    if (!strength) return;
    for (const transfer of transfers) {
      const constituencies =
        transfer.contest === "barcelona"
          ? [null]
          : cardTransferList(
              transfer.constituencies,
              Q[transfer.contest + "_constituencies"],
              "constituencies",
            );
      const demographics =
        transfer.contest === "parlament"
          ? cardTransferList(
              transfer.demographics,
              Q.parlament_demographics,
              "demographics",
            )
          : [null];
      for (const c of constituencies)
        for (const d of demographics) {
          const lineup = cardCellParties(Q, transfer.contest, c);
          const from = resolveCardParty(
            Q,
            transfer.contest,
            c,
            d,
            transfer.from,
          );
          const to = resolveCardParty(Q, transfer.contest, c, d, transfer.to);
          // A later ballot change can remove a destination. Retain those voters;
          // do not redirect them or accumulate a debt for a future reappearance.
          if (!lineup.includes(from) || !lineup.includes(to)) continue;
          cardSupportTransfer(Q, {
            ...transfer,
            amount: transfer.amount * strength,
            ...(c === null ? {} : { constituencies: [c] }),
            ...(d === null ? {} : { demographics: [d] }),
          });
        }
    }
  }

  function applyPoliticalEffect(Q, definition) {
    const def = {
      duration: 12,
      shape: "exponential",
      halfLife: 3,
      immediate: 1,
      monthly: 0.1,
      noise: 0,
      changes: {},
      transfers: [],
      ...definition,
    };
    if (
      !def.id ||
      typeof def.id !== "string" ||
      ["__proto__", "constructor", "prototype"].includes(def.id)
    )
      throw new Error("Political effect requires a safe id");
    if (
      !Number.isInteger(def.duration) ||
      def.duration < 1 ||
      def.duration > 120 ||
      !["exponential", "linear", "hump"].includes(def.shape) ||
      !Number.isFinite(def.halfLife) ||
      def.halfLife <= 0 ||
      !Number.isFinite(def.immediate) ||
      def.immediate < 0 ||
      !Number.isFinite(def.monthly) ||
      def.monthly < 0 ||
      !Number.isFinite(def.noise) ||
      def.noise < 0 ||
      def.noise > 1
    )
      throw new Error("Invalid political effect envelope");
    for (const [key, amount] of Object.entries(def.changes)) {
      if (
        !EFFECT_TARGETS.has(key) ||
        !Number.isFinite(amount) ||
        !Number.isFinite(Q[key])
      )
        throw new Error("Invalid political effect target: " + key);
    }
    if (!Array.isArray(def.transfers))
      throw new Error("Political effect transfers must be an array");
    // Validate all routes without partially changing the actual electorate.
    const probe = JSON.parse(JSON.stringify(Q));
    for (const transfer of def.transfers) cardSupportTransfer(probe, transfer);
    const saved = JSON.parse(JSON.stringify(def));
    let rng = (Q.game_random_seed || 1) >>> 0;
    for (const char of def.id + ":" + (Q.time || 0))
      rng = Math.imul(rng ^ char.charCodeAt(0), 16777619) >>> 0;
    Q.political_effects = Q.political_effects || {};
    // Same-topic reactions replace the remaining tail, preventing farming by
    // toggling a policy. A new action still has its own immediate consequence.
    Q.political_effects[def.id] = {
      def: saved,
      age: 0,
      rng: rng || 1,
      strength: 0,
    };
    applyEffectChanges(Q, saved.changes, saved.immediate);
    applyEffectTransfers(Q, saved.transfers, saved.immediate);
  }

  function clearPoliticalEffect(Q, id) {
    if (Q.political_effects) delete Q.political_effects[id];
  }

  function advancePoliticalEffects(Q) {
    const active = [];
    for (const entry of Object.values(Q.political_effects || {})) {
      const def = entry.def;
      entry.age += 1;
      const age = entry.age;
      let shape =
        def.shape === "exponential"
          ? Math.pow(0.5, age / def.halfLife)
          : def.shape === "linear"
            ? Math.max(0, 1 - (age - 1) / def.duration)
            : Math.sin((Math.PI * age) / (def.duration + 1));
      if (def.noise) {
        // Independent saved stream: optional decay noise cannot reshuffle events
        // or other gameplay randomness. Bounded jitter never reverses the sign.
        let x = entry.rng;
        x ^= x << 13;
        x ^= x >>> 17;
        x ^= x << 5;
        entry.rng = x >>> 0;
        shape *= 1 + def.noise * ((2 * entry.rng) / 4294967296 - 1);
      }
      const strength = def.monthly * shape;
      entry.strength = strength;
      applyEffectChanges(Q, def.changes, strength);
      active.push({ entry, strength });
    }
    return active;
  }

  function spaSupportInject(Q, family, c, delta, from) {
    // Every way this call can fail used to fail SILENTLY: a misspelled
    // constituency ("calaunya") just skipped the loop, and a decimal-comma
    // delta ("2,5") made Math.min return NaN, which sails past `<= 0` and
    // writes NaN into both parties' support for the rest of the save.
    const amount = Number(delta);
    if (!Number.isFinite(amount)) {
      console.error(
        "spaSupportInject: delta is not a number (" +
          JSON.stringify(delta) +
          ") injecting " +
          family +
          " from " +
          from +
          " in " +
          c +
          " — call skipped. A decimal COMMA does this.",
      );
      return;
    }
    const everywhere = c === "all";
    const known = Q.congreso_constituencies || [];
    if (!everywhere && known.indexOf(c) === -1) {
      console.error(
        'spaSupportInject: unknown constituency "' +
          c +
          '" injecting ' +
          family +
          " from " +
          from +
          " — nothing injected. Known: " +
          known.join(", "),
      );
      return;
    }
    const cs = everywhere ? known : [c];
    for (const cc of cs) {
      const toKey = resolveBloc(Q, cc, family);
      const fromKey = resolveBloc(Q, cc, from);
      const lineup = (Q["congreso_parties_" + cc] || []).concat([ABSTAIN]);
      if (!lineup.includes(toKey) || !lineup.includes(fromKey)) {
        // Skipping is CORRECT for 'all' — not every party runs everywhere. But
        // if a specific constituency was named, the call did nothing at all.
        if (!everywhere) {
          console.error(
            "spaSupportInject: " +
              (lineup.includes(toKey) ? fromKey : toKey) +
              " is not in the " +
              cc +
              " lineup — nothing injected.",
          );
        }
        continue;
      }
      const fromCur = sup(Q, fromKey, cc);
      const actual = Math.min(amount, fromCur * 0.5);
      if (actual <= 0) continue;
      setSup(Q, fromKey, cc, fromCur - actual);
      setSup(Q, toKey, cc, sup(Q, toKey, cc) + actual);
    }
  }

  const CONGRESO_REPEAT_LEFT = new Set([
    "podemos",
    "up",
    "sumar",
    "iu",
    "compromis",
    "mes",
    "mpais",
    "ecp",
    "cecp",
    "csqp",
    "icv",
  ]);
  const CONGRESO_REPEAT_DEMOBILIZATION = 0.16;
  const CONGRESO_REPEAT_CHANNELING_LOSS = 0.12;
  function callCongresoRepeatElection(Q) {
    // The pending repeat is shared by all failed-negotiation routes. A later
    // election advances the normal schedule, allowing another genuine repeat.
    if (
      Q.congreso_repeat_election_time === Q.next_spanish_election_time &&
      Q.next_spanish_election_time > Q.time
    )
      return false;
    Q.next_spanish_election_time = Q.time + 6;
    const month = Q.month - 1 + 6;
    Q.next_spanish_election_month = (month % 12) + 1;
    Q.next_spanish_election_year = Q.year + Math.floor(month / 12);
    Q.congreso_repeat_election_time = Q.next_spanish_election_time;
    for (const c of Q.congreso_constituencies || []) {
      // Use actual ballot stocks, not aliases: separate allies each lose the
      // same fraction, while a merged list is charged only once.
      for (const party of new Set(Q["congreso_parties_" + c] || [])) {
        if (!CONGRESO_REPEAT_LEFT.has(party)) continue;
        const support = sup(Q, party, c);
        if (support <= 0) continue;
        // Basque left participation is less sensitive to a repeat election;
        // reduced channeling still applies everywhere, including Euskadi.
        const amount =
          support * (c === "euskadi" ? 0.06 : CONGRESO_REPEAT_DEMOBILIZATION);
        setSup(Q, party, c, support - amount);
        setSup(Q, ABSTAIN, c, sup(Q, ABSTAIN, c) + amount);
      }
    }
    Q.podemos_channeling = clamp(
      (Q.podemos_channeling || 0) - CONGRESO_REPEAT_CHANNELING_LOSS,
      0,
      1,
    );
    return true;
  }

  // ===========================================================================
  // CONGRESO LINEUP GATES
  //
  // The engine's ONLY notion of "this party is on the ballot" is `support > 0`
  // (see `activeParties`). The `spa_*_active` / `upn_in_pp` flags that content
  // sets are a second, purely declarative notion of the same fact — this is
  // what reconciles them, by MOVING support so the vote matches the flags.
  // Without it a flag is inert: BNG kept winning Galicia seats while
  // `spa_bng_active` was false, and UPN won none while running separately.
  //
  // Two relations, deliberately distinct:
  //   • GATES      — a regional party drains from, or returns to, a MIX of
  //                  national donors (UPN out of the PP bloc, BNG out of the
  //                  left bloc). The mix is weighted, and constituency-specific
  //                  for free, because a donor that is not live cannot donate.
  //   • SUCCESSORS — one party's vote simply BECOMES another's, 100% and with
  //                  no mix (Amaiur → EH Bildu; PP+Cs+UPN → Navarra Suma).
  //
  // Support is only ever MOVED: a constituency total is invariant across a
  // reconcile. Nothing is conjured for a party that starts running, and nothing
  // evaporates when one stops.
  //
  // Acts on flag TRANSITIONS only (tracked in `<gate>_applied`), so it is safe
  // to call every tick and safe to call twice — including after a save/load,
  // where `on-arrival` never re-runs. The one-time structural move happens
  // once; the continuous monthly dynamics (4b's PP→UPN corruption bleed, etc.)
  // take over from there.
  // ===========================================================================

  // How much of what a donor holds it may give up in a single split. This is
  // the negative-support guard, NOT a balance knob — `share` below does the
  // real sizing. (Deliberately looser than spaSupportInject's 0.5: that is a
  // nudge primitive, this is a structural split, and UPN genuinely is most of
  // the PP's Navarra vote.)
  const DONOR_MAX_DRAIN = 0.9;

  // How far a driver may shift a mix away from its anchor donor.
  const DONOR_SHIFT_MAX = 0.3;

  // `share` = fraction of the live donor pool the party takes when its gate
  // first turns on with nothing stashed. Once it has folded at least once, the
  // stashed magnitude wins, so a flip-flop round trip cannot resize the party.
  const LINEUP_GATES = [
    // Right-regionalist: drain the PP bloc, Cs/Vox taking a slice when live.
    {
      party: "upn",
      where: ["navarra"],
      side: "right",
      gate: "upn_in_pp",
      invert: true,
      share: 0.75,
    },
    {
      party: "fac",
      where: ["rest"],
      side: "right",
      gate: "spa_foro_active",
      share: 0.0125,
    },
    // Peripheral left: drain the Podemos family, PSOE a bit, IU when separate.
    {
      party: "bng",
      where: ["galicia"],
      side: "left",
      gate: "spa_bng_active",
      share: 0.2,
    },
    {
      party: "compromis",
      where: ["valencia"],
      side: "left",
      gate: "spa_compromis_active",
      share: 0.22,
    },
    {
      party: "mes",
      where: ["balears"],
      side: "left",
      gate: "spa_mes_active",
      share: 0.18,
    },
  ];

  const LINEUP_SUCCESSORS = [
    // EH Bildu carries the basque left; Amaiur is the pre-2012 label whose
    // vote it inherits. `Q.amaiur_congreso_s` (the Nov-2011 seat count) is a
    // historical record of an election that happened before the game opens, and
    // is deliberately NOT touched by this. (careful with the use of bildu vs ehbildu in the code)
    {
      from: ["amaiur"],
      to: "ehbildu",
      where: ["navarra", "euskadi"],
      gate: "spa_ehbildu_active",
    },
    // Navarra Suma: PP, Cs and UPN contest Navarra on a single list.
    {
      from: ["pp", "cs", "upn"],
      to: "nsuma",
      where: ["navarra"],
      gate: "spa_nsuma_formed",
    },
  ];

  function inLineup(Q, p, c) {
    const l = Q["congreso_parties_" + c];
    return !!l && l.indexOf(p) !== -1;
  }

  // Live donors for `side` in c, as [key, weight] with weights summing to 1.
  // Every modifier here reuses a dial the engine already uses for the SAME
  // causal claim elsewhere — that is the only reason these numbers mean
  // anything rather than being invented.
  function donorMix(Q, c, side) {
    let base;
    if (side === "right") {
      // PP sheds to Cs/Vox as corruption mounts: the same variable, and the
      // same claim, as step 4b's PP→Cs bleed.
      const t = clamp((Q.corruption_pp || 0) / 100, 0, 1) * DONOR_SHIFT_MAX;
      base = [
        ["pp", 0.75 - t],
        ["cs", 0.15 + t * 0.6],
        ["vox", 0.1 + t * 0.4],
      ];
    } else {
      // The peripheral left sits where the discontent sits. `podemos_channeling`
      // is step 4f's own PSOE⇄Podemos dial, and ECON already gives compromis
      // (+0.05) and mes (+0.04) positive dissent coefficients against PSOE's
      // negative one (-0.03).
      // Spanish dissent outside Catalunya (step 7b).
      const dissent =
        (Q.social_dissent || 0) +
        (c === "catalunya" ? 0 : Q.spa_dissent_offset || 0);
      const t =
        clamp(0.6 * (Q.podemos_channeling || 0) + 0.4 * (dissent / 100), 0, 1) *
        DONOR_SHIFT_MAX;
      base = [
        ["podemos", 0.7 + t],
        ["psoe", 0.3 - t],
      ];
      // IU funds its own share only while it runs separately from UP.
      if (!Q.iu_in_up) base.push(["iu", 0.15]);
    }

    const live = [];
    const seen = {};
    let sum = 0;
    for (const entry of base) {
      const alias = entry[0];
      const w = entry[1];
      if (w <= 0) continue;
      // 'podemos' must land on whichever key currently carries the bloc. podKey
      // only knows up/podemos, so sumar is checked ahead of it here, matching
      // what congreso_coalition.scene.dry treats as the left carrier.
      const key =
        alias === "podemos"
          ? liveAmong(Q, c, ["sumar", "up", "podemos"], "podemos")
          : resolveBloc(Q, c, alias);
      if (seen[key] || sup(Q, key, c) <= 0) continue;
      seen[key] = true;
      live.push([key, w]);
      sum += w;
    }
    return sum > 0 ? live.map((kw) => [kw[0], kw[1] / sum]) : [];
  }

  function distribute(Q, c, mix, amount, sign) {
    for (const kw of mix) {
      setSup(Q, kw[0], c, sup(Q, kw[0], c) + sign * amount * kw[1]);
    }
  }

  // Empty `p` into its donors, remembering how much so a later re-activation
  // restores the same party rather than a fresh share of a drifted pool.
  function foldParty(Q, p, c, side) {
    const amount = sup(Q, p, c);
    if (amount <= 0) return;
    const mix = donorMix(Q, c, side);
    if (!mix.length) return; // nowhere sensible to put it — leave it standing
    Q[p + "_congreso_" + c + "_stashed"] = amount;
    setSup(Q, p, c, 0);
    distribute(Q, c, mix, amount, 1);
  }

  function splitParty(Q, p, c, side, share) {
    const mix = donorMix(Q, c, side);
    if (!mix.length) return;
    const stash = Q[p + "_congreso_" + c + "_stashed"] || 0;
    let pool = 0;
    for (const kw of mix) pool += sup(Q, kw[0], c);
    let amount = stash > 0 ? stash : pool * share;
    for (const kw of mix) {
      amount = Math.min(amount, (sup(Q, kw[0], c) * DONOR_MAX_DRAIN) / kw[1]);
    }
    if (amount <= 0) return;
    distribute(Q, c, mix, amount, -1);
    setSup(Q, p, c, sup(Q, p, c) + amount);
    Q[p + "_congreso_" + c + "_stashed"] = 0;
  }

  function foldSuccessor(Q, from, to, c) {
    let moved = 0;
    for (const f of from) {
      const amount = sup(Q, f, c);
      if (amount <= 0) continue;
      Q[f + "_congreso_" + c + "_stashed"] = amount;
      setSup(Q, f, c, 0);
      moved += amount;
    }
    if (moved > 0) setSup(Q, to, c, sup(Q, to, c) + moved);
  }

  function splitSuccessor(Q, from, to, c) {
    const held = sup(Q, to, c);
    let stashTotal = 0;
    for (const f of from)
      stashTotal += Q[f + "_congreso_" + c + "_stashed"] || 0;
    if (held <= 0 || stashTotal <= 0) return;
    // Hand back in the proportions they went in, scaled to whatever the joint
    // list actually holds now — it will have drifted since the merge.
    for (const f of from) {
      const stash = Q[f + "_congreso_" + c + "_stashed"] || 0;
      if (stash <= 0) continue;
      setSup(Q, f, c, sup(Q, f, c) + held * (stash / stashTotal));
      Q[f + "_congreso_" + c + "_stashed"] = 0;
    }
    setSup(Q, to, c, 0);
  }

  function reconcileCongresoLineup(Q) {
    if (!Q || !Q.congreso_constituencies) return;

    for (const row of LINEUP_GATES) {
      const key = row.gate + "_applied";
      // A first run ADOPTS whatever the save already looks like, so a party
      // that is already live is never "activated" a second time.
      if (Q[key] == null) {
        Q[key] = row.where.some((c) => sup(Q, row.party, c) > 0);
      }
      const want = row.invert ? !Q[row.gate] : !!Q[row.gate];
      if (Q[key] === want) continue;
      for (const c of row.where) {
        if (!inLineup(Q, row.party, c)) continue;
        if (want) splitParty(Q, row.party, c, row.side, row.share);
        else foldParty(Q, row.party, c, row.side);
      }
      Q[key] = want;
    }

    for (const row of LINEUP_SUCCESSORS) {
      const key = row.gate + "_applied";
      if (Q[key] == null) {
        Q[key] = !row.where.some((c) => row.from.some((f) => sup(Q, f, c) > 0));
      }
      const want = !!Q[row.gate];
      if (Q[key] === want) continue;
      for (const c of row.where) {
        if (!inLineup(Q, row.to, c)) continue;
        if (want) foldSuccessor(Q, row.from, row.to, c);
        else splitSuccessor(Q, row.from, row.to, c);
      }
      Q[key] = want;
    }
  }

  // Take this profile once before any monthly/event transfers. CUP's live
  // national valid-vote share supplies size, while formal roles supply its
  // credibility as an alternative. A pooled ballot has no separate CUP stock.
  function getParlamentDisappointmentProfile(Q) {
    const provinces = Q.parlament_constituencies || [];
    const demographics = Q.parlament_demographics || [];
    let valid = 0;
    let cup = 0;
    for (const province of provinces)
      for (const demo of demographics) {
        const population = Math.max(
          0,
          Number(Q[`parlament_${province}_${demo}_pop`]) || 0,
        );
        for (const party of new Set(Q.parties || [])) {
          if (party === "abstain") continue;
          const votes =
            population *
            Math.max(
              0,
              Number(Q[`${party}_parlament_${province}_${demo}_support`]) || 0,
            );
          valid += votes;
          if (party === "cup") cup += votes;
        }
      }
    const share = valid > 0 ? (100 * cup) / valid : 0;
    const pressure = Math.max(0, share - 6) / 2;
    const sizeFactor = 0.35 + 0.65 / (1 + pressure * pressure);
    const carriers = parlamentFamilyCarriers(Q, provinces[0], demographics[0]);
    const hasCup = (parties) =>
      (parties || []).some(
        (p) => p === "cup" || (coalitionFamilies(Q, p) || []).includes("cup"),
      );
    let credibility = hasCup(Q.cat_coalition)
      ? 0.25
      : hasCup(Q.cat_coalition_support)
        ? 0.6
        : hasCup(Q.cat_coalition_abstain)
          ? 0.85
          : 1;
    if (
      carriers.cup !== "cup" ||
      (Q.player_party === "cup" && Q.broken_roadmap)
    )
      credibility = 0;
    return {
      share,
      sizeFactor,
      credibility,
      cupFactor: sizeFactor * credibility,
      frustrationSquared:
        clamp(Q.parlament_disappointment?.frustration || 0, 0, 1) ** 2,
      fncAvailable: Q.fnc_formed === true && Q.pxc_dissolved === true,
      breachMultiplier: Q.broken_roadmap ? 1.5 : 1,
    };
  }

  // FNC's electorate: small-town interior and the self-employed, strongest
  // around Girona, weakest among educated and young voters. Normalized over
  // the Parlament population, so it reshapes where FNC recruits, not how much.
  const FNC_REACH_PROVINCE = {
    barcelona: 0.85,
    girona: 2,
    lleida: 1.4,
    tarragona: 1,
  };
  const FNC_REACH_DEMOGRAPHIC = {
    rural: 1.8,
    buss: 1.4,
    ind: 1.1,
    unemployed: 1,
    retired: 0.8,
    young: 0.7,
    middle: 0.5,
  };
  function fncReach(Q, province, demographic) {
    const raw = (c, d) =>
      (FNC_REACH_PROVINCE[c] ?? 1) * (FNC_REACH_DEMOGRAPHIC[d] ?? 1);
    let population = 0;
    let weighted = 0;
    for (const c of Q.parlament_constituencies || [])
      for (const d of Q.parlament_demographics || []) {
        const pop = Math.max(0, Number(Q[`parlament_${c}_${d}_pop`]) || 0);
        population += pop;
        weighted += pop * raw(c, d);
      }
    return weighted > 0
      ? (raw(province, demographic) * population) / weighted
      : 1;
  }

  // Only a portion of blocked CUP recruitment finds FNC. The monthly remainder
  // stays with its donor; a fixed event loss can assign it to abstention instead.
  function splitParlamentDisappointmentGain(
    Q,
    from,
    amount,
    profile,
    reach = 1,
  ) {
    profile = profile || getParlamentDisappointmentProfile(Q);
    const cup = amount * profile.cupFactor;
    const affinity = from === "icr" ? 0.5 : from === "il" ? 0.1 : 0;
    const fnc = profile.fncAvailable
      ? Math.min(
          amount - cup,
          (amount - cup) *
            affinity *
            profile.frustrationSquared *
            profile.breachMultiplier *
            reach,
        )
      : 0;
    return { cup, fnc, retained: amount - cup - fnc };
  }

  // A finite susceptible fraction of mainstream voters can switch under
  // prolonged disappointment. These are authored capacities, not vote targets.
  function advanceParlamentDisappointment(Q) {
    if (!Q.parlament_disappointment)
      Q.parlament_disappointment = { version: 1, frustration: 0, cells: {} };
    const state = Q.parlament_disappointment;
    const movement = clamp(((Q.independence_movement ?? 45) - 45) / 40, 0, 1);
    const distrust = clamp(
      (40 - (Q.independence_trust_perceived ?? Q.independence_trust ?? 40)) /
        25,
      0,
      1,
    );
    const pressure = movement * distrust;
    const rate = pressure > state.frustration ? 0.08 : 0.12;
    state.frustration += (pressure - state.frustration) * rate;
    state.pressure = pressure;
  }

  function buildParlamentDisappointmentTransfers(Q, context) {
    const state = Q.parlament_disappointment;
    if (!state) return [];
    const key = context.province + "." + context.demographic;
    const carriers = context.carriers;
    if (!state.cells[key]) {
      const cells = {};
      for (const family of ["icr", "il"]) {
        const carrier = carriers[family];
        // A joint list's support is counted once, split between its sources.
        const owners = ["icr", "il"].filter(
          (f) => carriers[f] === carrier,
        ).length;
        cells[family] = {
          remaining: carrier
            ? (Math.max(0, context.support[carrier] || 0) * 0.12) / owners
            : 0,
        };
      }
      state.cells[key] = cells;
    }
    const requests = [];
    const scale = clamp(context.scale ?? 1, 0, 2);
    const profile =
      context.disappointmentProfile || getParlamentDisappointmentProfile(Q);
    for (const family of ["icr", "il"]) {
      const stock = state.cells[key][family];
      const source = carriers[family];
      if (!source) continue;
      const request = (to, rate, mechanism) => {
        if (!carriers[to] || carriers[to] === source || rate <= 0) return;
        requests.push({
          from: family,
          to,
          mechanism,
          amount: stock.remaining * rate * scale,
          onSettled: (realized) => {
            stock.remaining = Math.max(0, stock.remaining - realized);
          },
        });
      };
      // CUP also responds to current low trust, but its event response remains
      // the faster channel. FNC needs both accumulated and current frustration.
      const reach = fncReach(Q, context.province, context.demographic);
      const split = splitParlamentDisappointmentGain(
        Q,
        family,
        0.02 * state.pressure,
        profile,
        reach,
      );
      request("cup", split.cup, "nonlinear.cup_sustained_disappointment");
      request("fnc", split.fnc, "nonlinear.fnc_disappointment_diversion");
      if (
        family === "icr" &&
        Q.fnc_formed === true &&
        Q.pxc_dissolved === true
      ) {
        request(
          "fnc",
          0.08 * state.frustration * state.frustration * state.pressure * reach,
          "nonlinear.fnc_accumulated_disappointment",
        );
      }
    }
    return requests;
  }

  function buildParlamentCorruptionTransfers(Q, context) {
    const count = Math.max(0, Number(Q.corruption_events_ciu) || 0);
    if (!count || !Number.isFinite(count)) return [];
    const identities = { ciu: 1, cdc: 0.8, dl: 0.6, pdcat: 0.4, junts: 0.2 };
    const carriers = context.carriers;
    const responsibility =
      context.responsibility || getParlamentResponsibility(Q);
    const requests = [];
    // Actual ballot membership matters; stale flags on an inactive list do not.
    const ercSharesList = ["jxsi", "jxcat"].some(
      (list) => carriers.il === list && Q["erc_in_" + list] === true,
    );
    const addSource = (family, identity) => {
      const carrier = carriers[family];
      const support = Math.max(0, Number(context.support[carrier]) || 0);
      if (!carrier || !support) return;
      const coalition = carrier === "jxsi" || carrier === "jxcat";
      const members = coalition
        ? 1 +
          Number(!!Q["erc_in_" + carrier]) +
          Number(!!Q["cup_in_" + carrier])
        : 1;
      // Coalition dilution approximates legacy exposure; merged support does
      // not retain individual CDC/ ERC affinities. Count is never reset here.
      const exposure =
        (identities[identity] ?? identities.cdc) *
        (coalition ? 0.65 / members : 1);
      const destinations = Object.entries({
        cup: 0.4,
        il: 0.25,
        fl: 0.15,
        abs: 0.2,
      })
        .filter(
          ([to]) =>
            carriers[to] &&
            carriers[to] !== carrier &&
            !(to === "il" && ercSharesList),
        )
        .map(([to, weight]) => [to, weight * (responsibility[to] ? 0.25 : 1)]);
      const total = destinations.reduce((sum, [, weight]) => sum + weight, 0);
      // Further scandals saturate smoothly. Shrinking donor support reduces
      // later losses, without a hard electoral floor or a new gameplay variable.
      const loss = support * 0.006 * (count / (1 + count)) * exposure;
      for (const [to, weight] of destinations)
        requests.push({
          mechanism: "nonlinear.identity_corruption",
          from: family,
          to,
          amount: (loss * weight) / total,
        });
    };
    const carrier = carriers.icr;
    const identity = Object.prototype.hasOwnProperty.call(identities, carrier)
      ? carrier
      : Q.parlament_current_ciu;
    addSource("icr", identity);
    if (Q.pdcat_split && carriers.pdcat && carriers.pdcat !== carrier)
      addSource("pdcat", "pdcat");
    return requests;
  }

  // --- Congreso district magnitudes (LOREG art. 162) -------------------------
  // Official municipal-register population on 1 January (INE table 2852),
  // 2010-2021, keyed by the district names election_algorithm uses.
  const CONGRESO_POPULATION_FIRST_YEAR = 2010;
  const CONGRESO_POPULATION = {
    Barcelona: [
      5511147, 5529099, 5552050, 5540925, 5523784, 5523922, 5542680, 5576037,
      5609350, 5664579, 5743402, 5714730,
    ],
    Girona: [
      753046, 756810, 761627, 761632, 756156, 753054, 753576, 755716, 761947,
      771044, 781788, 786596,
    ],
    Lleida: [
      439768, 442308, 443032, 440915, 438001, 436029, 434041, 432384, 432866,
      434930, 438517, 439727,
    ],
    Tarragona: [
      808420, 811401, 814199, 810178, 800962, 795101, 792299, 791693, 795902,
      804664, 816772, 822309,
    ],
    "Alicante/Alacant": [
      1926285, 1934127, 1943910, 1945642, 1868438, 1855047, 1836459, 1825332,
      1838819, 1858683, 1879888, 1881762,
    ],
    "Castellón/Castelló": [
      604274, 604344, 604564, 601699, 587508, 582327, 579245, 575470, 576898,
      579962, 585590, 587064,
    ],
    "Valencia/València": [
      2581147, 2578719, 2580792, 2566474, 2548898, 2543315, 2544264, 2540707,
      2547986, 2565124, 2591875, 2589312,
    ],
    "Balears (Illes)": [
      1106049, 1113114, 1119439, 1111674, 1103442, 1104479, 1107220, 1115999,
      1128908, 1149460, 1171543, 1173008,
    ],
    Navarra: [
      636924, 642051, 644566, 644477, 640790, 640476, 640647, 643234, 647554,
      654214, 661197, 661537,
    ],
    "Araba/Álava": [
      317352, 319227, 322557, 321417, 321932, 323648, 324126, 326574, 328868,
      331549, 333940, 333626,
    ],
    Bizkaia: [
      1153724, 1155772, 1158439, 1156447, 1151905, 1148775, 1147576, 1148302,
      1149628, 1152651, 1159443, 1154334,
    ],
    Gipuzkoa: [
      707263, 709607, 712097, 713818, 715148, 716834, 717832, 719282, 720592,
      723576, 727121, 726033,
    ],
    "Coruña (A)": [
      1146458, 1147124, 1143911, 1138161, 1132735, 1127196, 1122799, 1120294,
      1119351, 1119596, 1121815, 1120134,
    ],
    Lugo: [
      353504, 351530, 348902, 346005, 342748, 339386, 336527, 333634, 331327,
      329587, 327946, 326013,
    ],
    Ourense: [
      335219, 333257, 330257, 326724, 322293, 318391, 314853, 311680, 309293,
      307651, 306650, 305223,
    ],
    Pontevedra: [
      962472, 963511, 958428, 955050, 950919, 947374, 944346, 942731, 941772,
      942665, 945408, 944275,
    ],
    Albacete: [
      401682, 402318, 402837, 400007, 396987, 394580, 392118, 390032, 388786,
      388167, 388270, 386464,
    ],
    Almería: [
      695560, 702819, 704219, 699329, 701688, 701211, 704297, 706672, 709340,
      716820, 727945, 731792,
    ],
    Asturias: [
      1084341, 1081487, 1077360, 1068165, 1061756, 1051229, 1042608, 1034960,
      1028244, 1022800, 1018784, 1011792,
    ],
    Ávila: [
      171896, 172704, 171265, 168825, 167015, 164925, 162514, 160700, 158498,
      157640, 157664, 158421,
    ],
    Badajoz: [
      692137, 693921, 694533, 693729, 690929, 686730, 684113, 679884, 676376,
      673559, 672137, 669943,
    ],
    Burgos: [
      374826, 375657, 374970, 371248, 366900, 364002, 360995, 358171, 357070,
      356958, 357650, 356055,
    ],
    Cáceres: [
      415083, 415446, 413597, 410275, 408703, 406267, 403665, 400036, 396487,
      394151, 391850, 389558,
    ],
    Cádiz: [
      1236739, 1243519, 1245164, 1238492, 1240175, 1240284, 1239889, 1239435,
      1238714, 1240155, 1244049, 1245960,
    ],
    Cantabria: [
      592250, 593121, 593861, 591888, 588656, 585179, 582206, 580295, 580229,
      581078, 582905, 584507,
    ],
    "Ciudad Real": [
      529453, 530175, 530250, 524962, 519613, 513713, 506888, 502578, 499100,
      495761, 495045, 492591,
    ],
    Córdoba: [
      805108, 805857, 804498, 802422, 799402, 795611, 791610, 788219, 785240,
      782979, 781451, 776789,
    ],
    Cuenca: [
      217716, 219138, 218036, 211899, 207449, 203841, 201071, 198718, 197222,
      196329, 196139, 195516,
    ],
    Granada: [
      918072, 924550, 922928, 919319, 919455, 917297, 915392, 912938, 912075,
      914678, 919168, 921338,
    ],
    Guadalajara: [
      251563, 256461, 259537, 257723, 255426, 253686, 252882, 253310, 254308,
      257762, 261995, 265588,
    ],
    Huelva: [
      518081, 521968, 522862, 520668, 519229, 520017, 519596, 518930, 519932,
      521870, 524278, 525835,
    ],
    Huesca: [
      228566, 228361, 227609, 226329, 224909, 222909, 221079, 219702, 219345,
      220461, 222687, 224264,
    ],
    Jaén: [
      670761, 670600, 670242, 664916, 659033, 654170, 648250, 643484, 638099,
      633564, 631381, 627190,
    ],
    León: [
      499284, 497799, 494451, 489752, 484694, 479395, 473604, 468316, 463746,
      460001, 456439, 451706,
    ],
    Madrid: [
      6458684, 6489680, 6498560, 6495551, 6454440, 6436996, 6466996, 6507184,
      6578079, 6663394, 6779888, 6751251,
    ],
    Málaga: [
      1609557, 1625827, 1641098, 1652999, 1621968, 1628973, 1629298, 1630615,
      1641121, 1661785, 1685920, 1695651,
    ],
    Murcia: [
      1461979, 1470069, 1474449, 1472049, 1466818, 1467288, 1464847, 1470273,
      1478509, 1493898, 1511251, 1518486,
    ],
    Palencia: [
      172510, 171668, 170713, 168955, 167609, 166035, 164644, 163390, 162035,
      160980, 160321, 159123,
    ],
    "Palmas (Las)": [
      1090605, 1096980, 1100813, 1103850, 1100027, 1098406, 1097800, 1100480,
      1109175, 1120406, 1131065, 1128539,
    ],
    "Rioja (La)": [
      322415, 322955, 323609, 322027, 319002, 317053, 315794, 315381, 315675,
      316798, 319914, 319796,
    ],
    Salamanca: [
      353619, 352986, 350564, 345548, 342459, 339395, 335985, 333603, 331473,
      330119, 329245, 327338,
    ],
    "S/C Tenerife": [
      1027914, 1029789, 1017531, 1014829, 1004788, 1001900, 1004124, 1007641,
      1018510, 1032983, 1044887, 1044405,
    ],
    Segovia: [
      164268, 164169, 163701, 161702, 159303, 157570, 155652, 154184, 153342,
      153129, 153478, 153663,
    ],
    Sevilla: [
      1917097, 1928962, 1938974, 1942155, 1941355, 1941480, 1939775, 1939527,
      1939887, 1942389, 1950219, 1947852,
    ],
    Soria: [
      95258, 95223, 94522, 93291, 92221, 91006, 90040, 88903, 88600, 88636,
      88884, 88747,
    ],
    Teruel: [
      145277, 144607, 143728, 142183, 140365, 138932, 136977, 135562, 134572,
      134137, 134176, 134545,
    ],
    Toledo: [
      697959, 707242, 711228, 706407, 699136, 693371, 688672, 686841, 687391,
      694844, 703772, 709403,
    ],
    Valladolid: [
      533640, 534874, 534280, 532284, 529157, 526288, 523679, 521130, 519851,
      519546, 520649, 519361,
    ],
    Zamora: [
      194214, 193383, 191612, 188270, 185432, 183436, 180406, 177404, 174549,
      172539, 170588, 168725,
    ],
    Zaragoza: [
      973252, 973325, 978130, 978638, 960111, 956006, 950507, 953486, 954811,
      964693, 972528, 967452,
    ],
    Ceuta: [
      80579, 82376, 84018, 84180, 84963, 84263, 84519, 84959, 85144, 84777,
      84202, 83517,
    ],
    Melilla: [
      76034, 78476, 80802, 83679, 84509, 85584, 86026, 86120, 86384, 86487,
      87076, 86261,
    ],
  };

  // Seats per Congreso district for an election held in year/month. The
  // convocation decree uses the latest official population, approved each
  // December: an election in year Y uses 1 January Y-1, or Y-2 when it is
  // called before that December approval (January and February polls). Each
  // province starts with 2 seats, Ceuta and Melilla with 1; the other 248 go by
  // largest remainder over the peninsular and island population. Years outside
  // the table reuse its nearest year.
  function congresoApportionment(year, month) {
    const electionYear = Number(year) || 2016;
    const census = electionYear - ((Number(month) || 6) <= 2 ? 2 : 1);
    const last =
      CONGRESO_POPULATION_FIRST_YEAR + CONGRESO_POPULATION.Madrid.length - 1;
    const index =
      clamp(census, CONGRESO_POPULATION_FIRST_YEAR, last) -
      CONGRESO_POPULATION_FIRST_YEAR;
    const seats = { Ceuta: 1, Melilla: 1 };
    const provinces = Object.keys(CONGRESO_POPULATION).filter(
      (name) => name !== "Ceuta" && name !== "Melilla",
    );
    const quota =
      provinces.reduce(
        (sum, name) => sum + CONGRESO_POPULATION[name][index],
        0,
      ) / 248;
    let assigned = 0;
    const remainders = provinces.map((name) => {
      const share = CONGRESO_POPULATION[name][index] / quota;
      seats[name] = 2 + Math.floor(share);
      assigned += Math.floor(share);
      return [name, share - Math.floor(share)];
    });
    remainders.sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    for (let i = 0; i < 248 - assigned; i++) seats[remainders[i][0]]++;
    return seats;
  }

  // source/lib/index.js forwards these helpers to the engine's G object.
  var api = {
    ercLocalAppeal,
    congresoApportionment,
    applyPoliticalEffect,
    clearPoliticalEffect,
    buildBrokenBurdensTransfers,
    governmentPlayerControl,
    governmentInitiativeTimer,
    initRandom,
    random,
    buildParlamentCorruptionTransfers,
    advanceParlamentDisappointment,
    getParlamentDisappointmentProfile,
    splitParlamentDisappointmentGain,
    fncReach,
    buildParlamentDisappointmentTransfers,
    buildParlamentCompetitionTransfers:
      parlamentCompetition.buildParlamentCompetitionTransfers,
    getFederalLeftLeadershipProfile:
      parlamentCompetition.getFederalLeftLeadershipProfile,
    buildParlamentParticipationTransfers:
      parlamentParticipation.buildParlamentParticipationTransfers,
    resetParlamentParticipation:
      parlamentParticipation.resetParlamentParticipation,
    resetParlamentSignalBaseline: resetParlamentSignalBaseline,
    applyParlamentTransfers: applyParlamentTransfers,
    getParlamentResponsibility: getParlamentResponsibility,
    buildParlamentResponsibilityTransfers:
      buildParlamentResponsibilityTransfers,
    engineTick: monthPasses,
    cardSupportTransfer: cardSupportTransfer,
    parlamentShift: parlamentShift,
    spaSupportInject: spaSupportInject,
    callCongresoRepeatElection,
    reconcileCongresoLineup: reconcileCongresoLineup,
    registerLaw: registerLaw,
    deactivateLaw: deactivateLaw,
    getLawsForUI: getLawsForUI,
  };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api; // Vite / vitest
  } else {
    window.RTI_CAT_ENGINE = api; // the old shell: no bundler, script tag only
  }
})();
