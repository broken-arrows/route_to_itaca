/* =============================================================================
 * source/lib/allegiances.js — GAME model, handed to the engine via the lib.
 * =============================================================================
 * Which parties a person has belonged to, as a function of live game state
 * (Q). This is irreducible Q-branching logic — "show DL only once Q.dl_formed",
 * and a few entries branch into DIFFERENT label sets — so it is CODE, not a
 * lookup table, and cannot live in glossary.json (which is data, and must stay
 * data so its text can be translated). It is keyed by the SAME glossary term id
 * the registry assigns, so a UI composes the two at render time:
 * glossary[id] (static facts) ⊕ allegiances[id](Q) (dynamic facts).
 *
 * Each function returns an ARRAY of PRESENTATION-NEUTRAL entries:
 *     { colour, label, note? }
 * `colour` is a token name ("erc") or, where the old palette never had a var
 * for a party, a raw hex ("#555555") — the same token-or-hex convention as
 * glossary.json. `note` (e.g. "former") is optional trailing plain text. NO
 * markup, NO CSS: each UI maps the token to its own palette and renders its own
 * span. (Ported from out/html/data.js's tooltipList closures via game.js.)
 *
 * Dual-consumable like cat_engine.js: Vite/vitest `require` it; the old
 * bundler-less shell loads it as a plain <script>, so it also publishes
 * window.RTI_ALLEGIANCES. Pure and DOM-free — reads only Q.
 * ========================================================================== */
(function () {
  "use strict";

  // Shared party/list affiliations for ERC members; dismissal from the advisor
  // roster alone is not departure from the party.
  function ercMember(Q, person) {
    if (Q[person + "_departed"]) {
      return [
        { colour: "erc", label: "ERC", note: "former" },
        { colour: "#464646", label: "indp." },
      ];
    }
    var list = [{ colour: "erc", label: "ERC" }];
    if (Q.jxsi_formed && Q.erc_in_jxsi)
      list.push({ colour: "jxsi", label: "JxSí" });
    if (Q.jxcat_formed && Q.erc_in_jxcat)
      list.push({ colour: "jxcat", label: "JxCat" });
    return list;
  }

  var allegiances = {
    alfred_bosch: function (Q) {
      return ercMember(Q, "alfred_bosch");
    },
    carles_mundo: function (Q) {
      return ercMember(Q, "carles_mundo");
    },
    dolors_bassa: function (Q) {
      return ercMember(Q, "dolors_bassa");
    },
    joan_tarda: function (Q) {
      return ercMember(Q, "joan_tarda");
    },
    marta_rovira: function (Q) {
      return ercMember(Q, "marta_rovira");
    },
    pere_aragones: function (Q) {
      return ercMember(Q, "pere_aragones");
    },
    roger_torrent: function (Q) {
      return ercMember(Q, "roger_torrent");
    },
    sergi_sabria: function (Q) {
      return ercMember(Q, "sergi_sabria");
    },
    teresa_jorda: function (Q) {
      return ercMember(Q, "teresa_jorda");
    },
    elisenda_paluzie: function (Q) {
      var list = [{ colour: "#010202", label: "ANC" }];
      if (Q.elisenda_paluzie_advisor && !Q.elisenda_paluzie_departed) {
        list.push({ colour: "erc", label: "ERC" });
      } else {
        list.push({ colour: "#464646", label: "indp." });
      }
      return list;
    },
    joan_josep_nuet: function (Q) {
      var joined =
        Q.joan_josep_nuet_advisor_available || Q.joan_josep_nuet_advisor;
      var list = [{ colour: "icv", label: "ICV-EUiA" }];
      if (Q.csqp_formed) list.push({ colour: "csqp", label: "CSQP" });
      if (Q.cecp_formed) list.push({ colour: "cecp", label: "CECP" });
      if (joined) {
        list.forEach(function (entry) {
          entry.note = "former";
        });
        return list.concat(ercMember(Q, "joan_josep_nuet"));
      }
      return list;
    },
    llu_s_companys: function (Q) {
      return [{ colour: "erc", label: "ERC" }];
    },
    francisco_franco: function (Q) {
      return [{ colour: "#555555", label: "FET y de las JONS" }];
    },
    campechano: function (Q) {
      return [
        { colour: "#555555", label: "FET y de las JONS", note: "former" },
        { colour: "#464646", label: "indp." },
      ];
    },
    preparao: function (Q) {
      return [{ colour: "#464646", label: "indp." }];
    },
    cap_per_avall: function (Q) {
      return [{ colour: "#464646", label: "indp." }];
    },
    jordi_pujol: function (Q) {
      return [
        { colour: "cdc", label: "CDC" },
        { colour: "ciu", label: "CiU" },
      ];
    },
    ferrusola: function (Q) {
      return [{ colour: "cdc", label: "CDC" }];
    },
    josep_anglada: function (Q) {
      if (Q.year < 2015) {
        return [{ colour: "pxc", label: "PxC" }];
      }
      return [
        { colour: "pxc", label: "PxC", note: "former" },
        { colour: "#464646", label: "indp." },
      ];
    },
    jordi_casacuberta: function (Q) {
      if (Q.year >= 2015) {
        return [{ colour: "fnc", label: "FNC" }];
      }
      return [{ colour: "#464646", label: "indp." }];
    },
    artur_mas: function (Q) {
      var list = [{ colour: "cdc", label: "CDC" }];
      if (Q.unio_split) {
        list.push({ colour: "ciu", label: "CiU", note: "former" });
      } else {
        list.push({ colour: "ciu", label: "CiU" });
      }
      if (Q.dl_formed) list.push({ colour: "dl", label: "DL" });
      if (Q.jxsi_formed) list.push({ colour: "jxsi", label: "JxSí" });
      if (Q.pdcat_formed) list.push({ colour: "pdcat", label: "PDeCAT" });
      if (Q.jxcat_formed && !Q.mas_ousted)
        list.push({ colour: "jxcat", label: "JxCat" });
      if (Q.junts_formed && !Q.mas_ousted)
        list.push({ colour: "junts", label: "Junts" });
      return list;
    },
    neus_munte: function (Q) {
      var list = [
        { colour: "#851412", label: "UGT", note: "former" },
        { colour: "cdc", label: "CDC" },
      ];
      if (Q.unio_split) {
        list.push({ colour: "ciu", label: "CiU", note: "former" });
      } else {
        list.push({ colour: "ciu", label: "CiU" });
      }
      if (Q.dl_formed) list.push({ colour: "dl", label: "DL" });
      if (Q.jxsi_formed) list.push({ colour: "jxsi", label: "JxSí" });
      if (Q.pdcat_formed) list.push({ colour: "pdcat", label: "PDeCAT" });
      return list;
    },
    carles_puigdemont: function (Q) {
      var list = [{ colour: "cdc", label: "CDC" }];
      if (Q.unio_split) {
        list.push({ colour: "ciu", label: "CiU", note: "former" });
      } else {
        list.push({ colour: "ciu", label: "CiU" });
      }
      if (Q.dl_formed) list.push({ colour: "dl", label: "DL" });
      if (Q.jxsi_formed) list.push({ colour: "jxsi", label: "JxSí" });
      if (Q.pdcat_formed && !Q.pdcat_split) {
        list.push({ colour: "pdcat", label: "PDeCAT" });
      } else if (Q.pdcat_formed) {
        list.push({ colour: "pdcat", label: "PDeCAT", note: "former" });
      }
      if (Q.jxcat_formed) list.push({ colour: "jxcat", label: "JxCat" });
      if (Q.junts_formed) list.push({ colour: "junts", label: "Junts" });
      return list;
    },
    josep_antoni_duran_i_lleida: function (Q) {
      var list = [{ colour: "unio", label: "UDC" }];
      if (Q.unio_split) {
        list.push({ colour: "ciu", label: "CiU", note: "former" });
      } else {
        list.push({ colour: "ciu", label: "CiU" });
      }
      return list;
    },
    jordi_sanchez: function (Q) {
      var list = [
        { colour: "icv", label: "ICV-EUiA", note: "former" },
        { colour: "#010202", label: "ANC" },
      ];
      if (Q.jxcat_formed && !Q.jxcat_dissolved) {
        list.push({ colour: "jxcat", label: "JxCat" });
      } else if (Q.jxcat_formed) {
        list.push({ colour: "jxcat", label: "JxCat", label: "former" });
      }
      return list;
    },
    jordi_cuixart: function (Q) {
      var list = [{ colour: "#e97202", label: "Òmnium Cultural" }];
      if (
        Q.jxcat_formed &&
        Q.jxcat_leader == "Jordi Cuixart" &&
        !Q.jxcat_dissolved
      ) {
        list.push({ colour: "jxcat", label: "JxCat" });
      } else if (Q.jxcat_formed && Q.jxcat_leader == "Jordi Cuixart") {
        list.push({ colour: "jxcat", label: "JxCat", label: "former" });
      }
      return list;
    },
    oriol_junqueras: function (Q) {
      var list = [{ colour: "erc", label: "ERC" }];
      if (Q.jxsi_formed) list.push({ colour: "jxsi", label: "JxSí" });
      if (Q.jxcat_formed && Q.erc_in_jxcat)
        list.push({ colour: "jxcat", label: "JxCat" });
      return list;
    },
    david_fern_ndez: function (Q) {
      return [{ colour: "#b8a12b", label: "CUP" }];
    },
    benet_salellas: function (Q) {
      return [{ colour: "#b8a12b", label: "CUP" }];
    },
    gabriela_serra: function () {
      return [{ colour: "#b8a12b", label: "CUP" }];
    },
    dolors_sabater: function (Q) {
      var list = [{ colour: "#b8a12b", label: "CUP" }];
      if (Q.year >= 2015)
        list.push({ colour: "#b8a12b", label: "Guanyem Badalona en Comú" });
      return list;
    },
    david_fern_ndez: function (Q) {
      return [{ colour: "#b8a12b", label: "CUP" }];
    },
    carles_riera: function (Q) {
      return [
        { colour: "#c50000", label: "Endavant" },
        { colour: "#b8a12b", label: "CUP" },
      ];
    },
    mireia_vehi: function (Q) {
      return [
        { colour: "#c50000", label: "Endavant" },
        { colour: "#b8a12b", label: "CUP" },
      ];
    },
    vial_aragones: function (Q) {
      return [
        { colour: "#c50000", label: "Endavant" },
        { colour: "#b8a12b", label: "CUP" },
      ];
    },
    eulalia_reguant: function (Q) {
      return [
        { colour: "#c50000", label: "Endavant" },
        { colour: "#b8a12b", label: "CUP" },
      ];
    },
    anna_gabriel: function (Q) {
      return [
        { colour: "#c50000", label: "Endavant" },
        { colour: "#b8a12b", label: "CUP" },
      ];
    },
    albert_botran: function (Q) {
      return [
        { colour: "#c11d4e", label: "Poble Lliure" },
        { colour: "#b8a12b", label: "CUP" },
      ];
    },
    antonio_banos: function (Q) {
      if (Q.parlament_coalition_sovereignty_banos_departure) {
        return [
          { colour: "#c11d4e", label: "Poble Lliure", note: "former" },
          { colour: "#b8a12b", label: "CUP", note: "former" },
          { colour: "#464646", label: "indp." },
        ];
      }
      return [
        { colour: "#c11d4e", label: "Poble Lliure" },
        { colour: "#b8a12b", label: "CUP" },
      ];
    },
    mireia_boya: function (Q) {
      return [
        { colour: "#c11d4e", label: "Poble Lliure" },
        { colour: "#b8a12b", label: "CUP" },
      ];
    },
    ines_arrimadas: function () {
      return [{ colour: "cs", label: "Cs" }];
    },
    xavier_garcia_albiol: function () {
      return [
        { colour: "pp", label: "PP" },
        { colour: "ppc", label: "PPC" },
      ];
    },
    albert_rivera: function (Q) {
      return [{ colour: "cs", label: "Cs" }];
    },
    alfons_l_pez_tena: function (Q) {
      return [{ colour: "si", label: "SI" }];
    },
    pere_navarro: function (Q) {
      var list = [{ colour: "psc", label: "PSC" }];
      if (Q.psc_leader != "Pere Navarro")
        list.push({ colour: "psoe", label: "PSOE" });
      return list;
    },
    al_cia_s_nchez_camacho: function (Q) {
      return [
        { colour: "pp", label: "PP" },
        { colour: "ppc", label: "PPC" },
      ];
    },
    joan_herrera: function (Q) {
      var list = [{ colour: "icv", label: "ICV-EUiA" }];
      if (Q.csqp_formed) list.push({ colour: "csqp", label: "CSQP" });
      return list;
    },
    arcadi_oliveres: function (Q) {
      var list = [{ colour: "#222222", label: "Procés Constituent" }];
      if (Q.csqp_formed && Q.csqp_leader == "Arcadi Oliveres") {
        list.push({ colour: "csqp", label: "CSQP" });
      }
      if (Q.cecp_formed && Q.cecp_leader == "Arcadi Oliveres") {
        list.push({ colour: "cecp", label: "CECP" });
      }
      return list;
    },
    lluis_rabell: function (Q) {
      if (Q.csqp_formed) {
        return [{ colour: "csqp", label: "CSQP" }];
      } else {
        return [{ colour: "#464646", label: "indp." }];
      }
    },
    mariano_rajoy: function (Q) {
      return [
        { colour: "#ffd700", label: "AP", note: "former" },
        { colour: "#0d2881", label: "UNE", note: "former" },
        { colour: "pp", label: "PP" },
      ];
    },
    aznar: function (Q) {
      return [
        { colour: "#ffd700", label: "AP", note: "former" },
        { colour: "pp", label: "PP" },
      ];
    },
    pedro_s_nchez: function (Q) {
      return [{ colour: "psoe", label: "PSOE" }];
    },
    eduardo_madina: function (Q) {
      return [
        { colour: "psc", label: "PSE-EE" },
        { colour: "psoe", label: "PSOE" },
      ];
    },
    susana_d_az: function (Q) {
      return [
        { colour: "psoe", label: "PSOE-A" },
        { colour: "psoe", label: "PSOE" },
      ];
    },
    felipe_gonz_lez: function (Q) {
      return [{ colour: "psoe", label: "PSOE" }];
    },
    alfredo_p_rez_rubalcaba: function (Q) {
      return [{ colour: "psoe", label: "PSOE" }];
    },
    joan_laporta_i_estruch: function (Q) {
      if (!(Q.year >= 2014) && !Q.joan_laporta_departed) {
        return [
          { colour: "si", label: "SI", note: "former" },
          { colour: "erc", label: "ERC" },
        ];
      } else {
        return [
          { colour: "si", label: "SI", note: "former" },
          { colour: "erc", label: "ERC", note: "former" },
          { colour: "#464646", label: "indp." },
        ];
      }
    },
    ada_colau: function (Q) {
      var list = [{ colour: "bcomu", label: "BComú" }];
      if (Q.csqp_formed) list.push({ colour: "csqp", label: "CSQP" });
      if (Q.cecp_formed) list.push({ colour: "cecp", label: "CECP" });
      if (Q.ecp_formed) list.push({ colour: "ecp", label: "ECP" });
      return list;
    },
    _ngel_ros: function (Q) {
      return [{ colour: "psc", label: "PSC" }];
    },
    montserrat_tura: function (Q) {
      var list = [];
      if (
        !(Q.psc_implosion_countdown < 0) ||
        Q.psc_leader == "Montserrat Tura" ||
        Q.psc_leader == "Àngel Ros"
      ) {
        list.push({ colour: "psc", label: "PSC" });
      } else {
        list.push({ colour: "psc", label: "PSC", note: "former" });
        list.push({ colour: "#464646", label: "indp." });
      }
      return list;
    },
    ernest_maragall: function (Q) {
      var list = [];
      if (Q.psc_leader == "Montserrat Tura") {
        list.push({ colour: "psc", label: "PSC" });
      } else {
        list.push({ colour: "psc", label: "PSC", note: "former" });
      }
      if (Q.ernest_maragall_advisor_available) {
        list.push({ colour: "erc", label: "ERC" });
      } else {
        list.push({ colour: "#464646", label: "indp." });
      }
      return list;
    },
    pasqual_maragall: function (Q) {
      return [{ colour: "psc", label: "PSC" }];
    },
    n_ria_parlon: function (Q) {
      if (Q.art155_ever) {
        return [
          { colour: "psc", label: "PSC", note: "former" },
          { colour: "#464646", label: "indp." },
        ];
      } else {
        return [{ colour: "psc", label: "PSC" }];
      }
    },
    miquel_iceta: function (Q) {
      return [{ colour: "psc", label: "PSC" }];
    },
    gabriel_rufian: function (Q) {
      return [
        { colour: "si", label: "Súmate" },
        { colour: "erc", label: "ERC" },
      ];
    },
    soraya_s_enz_de_santamar_a: function (Q) {
      return [{ colour: "pp", label: "PP" }];
    },
    pablo_casado: function (Q) {
      return [{ colour: "pp", label: "PP" }];
    },
    carme_forcadell: function (Q) {
      var list = [
        { colour: "#010202", label: "ANC" },
        // { colour: "#e97202", label: "Òmnium Cultural" },
      ];

      if (Q.jxsi_formed) {
        list.push({ colour: "jxsi", label: "JxSí" });
      }
      if (Q.erc_in_jxsi || Q.erc_in_jxcat) {
        list.push({ colour: "erc", label: "ERC" });
      }
      if (Q.jxcat_formed) {
        list.push({ colour: "jxcat", label: "JxCat" });
      }
      return list;
    },
    ra_l_romeva: function (Q) {
      if (!Q.jxsi_formed) {
        return [{ colour: "icv", label: "ICV-EUiA" }];
      } else {
        if (Q.jxcat_formed && Q.erc_in_jxcat) {
          return [
            { colour: "icv", label: "ICV-EUiA", note: "former" },
            { colour: "jxsi", label: "JxSí" },
            { colour: "jxcat", label: "JxCat" },
            { colour: "erc", label: "ERC" },
          ];
        } else if (Q.jxcat_formed && !Q.erc_in_jxcat) {
          return [
            { colour: "icv", label: "ICV-EUiA", note: "former" },
            { colour: "jxsi", label: "JxSí" },
            { colour: "erc", label: "ERC" },
          ];
        } else {
          return [
            { colour: "icv", label: "ICV-EUiA", note: "former" },
            { colour: "jxsi", label: "JxSí" },
          ];
        }
      }
    },
    cayo_lara: function (Q) {
      return [
        { colour: "#d70729", label: "PCE" },
        { colour: "iu", label: "IU" },
      ];
    },
    alberto_garzon: function (Q) {
      if (Q.iu_in_up) {
        return [
          { colour: "#d70729", label: "PCE" },
          { colour: "iu", label: "IU" },
          { colour: "up", label: "UP" },
        ];
      } else {
        return [
          { colour: "#d70729", label: "PCE" },
          { colour: "iu", label: "IU" },
        ];
      }
    },
    pablo_iglesias: function (Q) {
      if (Q.iu_in_up) {
        return [
          { colour: "podemos", label: "Podemos" },
          { colour: "up", label: "UP" },
        ];
      } else {
        return [{ colour: "podemos", label: "Podemos" }];
      }
    },
    echenique: function (Q) {
      if (Q.iu_in_up) {
        return [
          { colour: "podemos", label: "Podemos" },
          { colour: "up", label: "UP" },
        ];
      } else {
        return [{ colour: "podemos", label: "Podemos" }];
      }
    },
    carmena: function (Q) {
      var list = [
        { colour: "#d70729", label: "PCE", note: "former" },
        { colour: "mpais", label: "Ahora Madrid" },
      ];
      if (Q.spa_mpais_active) {
        list.push({ colour: "mpais", label: "Más País" });
      }
      return list;
    },
    errejon: function (Q) {
      if (Q.spa_mpais_active) {
        return [
          { colour: "podemos", label: "Podemos", note: "former" },
          { colour: "up", label: "UP", note: "former" },
          { colour: "mpais", label: "Más País" },
        ];
      }
      if (Q.iu_in_up) {
        return [
          { colour: "podemos", label: "Podemos" },
          { colour: "up", label: "UP" },
        ];
      } else {
        return [{ colour: "podemos", label: "Podemos" }];
      }
    },
    teresa_rodriguez: function (Q) {
      var list = [
        { colour: "iu", label: "IU", note: "former" },
        { colour: "podemos", label: "Podemos" },
      ];
      if (Q.iu_in_up) {
        list.push({ colour: "up", label: "UP" });
      }
      return list;
    },
    jaume_asens: function (Q) {
      var list = [{ colour: "bcomu", label: "BComú" }];
      if (Q.csqp_formed) list.push({ colour: "csqp", label: "CSQP" });
      if (Q.cecp_formed) list.push({ colour: "cecp", label: "CECP" });
      if (Q.ecp_formed) list.push({ colour: "ecp", label: "ECP" });
      return list;
    },
    joan_coscubiela: function (Q) {
      var list = [{ colour: "icv", label: "ICV-EUiA" }];
      if (Q.csqp_formed) list.push({ colour: "csqp", label: "CSQP" });
      if (Q.cecp_formed) list.push({ colour: "cecp", label: "CECP" });
      if (Q.ecp_formed) list.push({ colour: "ecp", label: "ECP" });
      return list;
    },
    xavier_domenech: function (Q) {
      var list = [{ colour: "#222222", label: "Procés Constituent" }];
      if (Q.csqp_formed) list.push({ colour: "csqp", label: "CSQP" });
      if (Q.cecp_formed) list.push({ colour: "cecp", label: "CECP" });
      if (Q.ecp_formed) list.push({ colour: "ecp", label: "ECP" });
      return list;
    },
    albano_dantefachin: function (Q) {
      var list;
      if (!Q.fr_formed) {
        list = [{ colour: "podemos", label: "Podemos" }];
        if (Q.csqp_formed) list.push({ colour: "csqp", label: "CSQP" });
        if (Q.cecp_formed) list.push({ colour: "cecp", label: "CECP" });
      } else {
        list = [
          { colour: "podemos", label: "Podemos", note: "former" },
          { colour: "csqp", label: "CSQP", note: "former" },
        ];
        if (Q.spa_fr_active) {
          list.push({ colour: "fr", label: "FR" });
        } else {
          list.push({ colour: "fr", label: "FR", note: "former" });
          list.push({ colour: "#464646", label: "indp." });
        }
      }
      return list;
    },
    elisenda_alamany: function (Q) {
      if (!Q.cecp_formed) {
        return [{ colour: "#464646", label: "indp." }];
      }
      if (Q.ecp_formed) {
        var list = [{ colour: "cecp", label: "CECP", note: "former" }];
        // "From May 2019 onward" — NOT `year >= 2019 && month >= 5`, which is
        // false for Jan–Apr of every later year (masked today only because
        // reaching 2020 ends the game).
        if (Q.year > 2019 || (Q.year == 2019 && Q.month >= 5)) {
          list.push({ colour: "erc", label: "ERC" });
        } else {
          list.push({ colour: "#464646", label: "indp." });
        }
        return list;
      }
      return [{ colour: "cecp", label: "CECP" }];
    },
  };

  // People who share a party or electoral list can share its state-dependent history.
  function registerPeople(ids, history) {
    for (var id of ids) allegiances[id] = history;
  }

  function fixedAffiliation(colour, label) {
    return function () {
      return [{ colour: colour, label: label }];
    };
  }

  function ciuHistory(Q, constituent) {
    var federation = { colour: "ciu", label: "CiU" };

    if (Q.unio_split) federation.note = "former";
    return [constituent, federation];
  }

  registerPeople(["joana_ortega", "meritxell_ruiz"], function (Q) {
    return ciuHistory(Q, { colour: "unio", label: "UDC" });
  });

  registerPeople(["ramon_espadaler"], function (Q) {
    var list = ciuHistory(Q, { colour: "unio", label: "UDC" });
    if (Q.unio_split && Q.year >= 2017) list[0].note = "former";
    if (Q.unio_split && Q.year >= 2017)
      list.push({ colour: "unio", label: "Units per Avançar" });
    return list;
  });

  registerPeople(["nuria_de_gispert"], function (Q) {
    var list = ciuHistory(Q, { colour: "unio", label: "UDC" });
    if (Q.unio_split) list[0].note = "former";
    if (Q.unio_split) list.push({ colour: "unio", label: "Demòcrates" });
    return list;
  });

  registerPeople(
    ["andreu_mas_colell", "felip_puig", "lluis_miquel_recoder"],
    function (Q) {
      return ciuHistory(Q, { colour: "cdc", label: "CDC" });
    },
  );

  registerPeople(
    [
      "marta_pascal",
      "irene_rigau",
      "jordi_baiget",
      "meritxell_borras",
      "santi_vila",
      "lluis_corominas",
    ],
    function (Q) {
      var list = ciuHistory(Q, { colour: "cdc", label: "CDC" });
      if (Q.pdcat_formed) list.push({ colour: "pdcat", label: "PDeCAT" });
      return list;
    },
  );

  registerPeople(
    [
      "jordi_turull",
      "miquel_buch",
      "josep_rull",
      "damia_calvet",
      "albert_batet",
    ],
    function (Q) {
      var list = ciuHistory(Q, { colour: "cdc", label: "CDC" });
      if (Q.pdcat_formed) list.push({ colour: "pdcat", label: "PDeCAT" });
      if (
        Q.jxsi_formed &&
        (Q.ciu_in_jxsi || Q.cdc_in_jxsi || Q.dl_in_jxsi || Q.pdcat_in_jxsi)
      )
        list.push({ colour: "jxsi", label: "JxSí" });
      if (Q.jxcat_formed) list.push({ colour: "jxcat", label: "JxCat" });
      if (Q.junts_formed) list.push({ colour: "junts", label: "Junts" });
      return list;
    },
  );

  registerPeople(["joaquim_forn"], function (Q) {
    var list = ciuHistory(Q, { colour: "cdc", label: "CDC" });
    if (Q.pdcat_formed) list.push({ colour: "pdcat", label: "PDeCAT" });
    if (Q.jxcat_formed) list.push({ colour: "jxcat", label: "JxCat" });
    if (Q.junts_formed) list.push({ colour: "junts", label: "Junts" });
    return list;
  });

  registerPeople(["francesc_homs", "carles_campuzano"], function (Q) {
    var list = ciuHistory(Q, { colour: "cdc", label: "CDC" });
    if (Q.dl_formed) list.push({ colour: "dl", label: "DL" });
    if (Q.pdcat_formed) list.push({ colour: "pdcat", label: "PDeCAT" });
    return list;
  });

  registerPeople(["xavier_trias"], function (Q) {
    var list = ciuHistory(Q, { colour: "cdc", label: "CDC" });
    if (Q.pdcat_formed) list.push({ colour: "pdcat", label: "PDeCAT" });
    return list;
  });

  registerPeople(
    ["elsa_artadi", "laura_borras", "victoria_alsina"],
    function (Q) {
      var list = [];
      if (Q.jxcat_formed) list.push({ colour: "jxcat", label: "JxCat" });
      if (Q.junts_formed) list.push({ colour: "junts", label: "Junts" });
      return list;
    },
  );

  registerPeople(["angels_chacon"], function (Q) {
    var federation = { colour: "ciu", label: "CiU" };
    if (Q.unio_split) federation.note = "former";
    var list = [federation];
    if (Q.pdcat_formed) {
      list.push({ colour: "pdcat", label: "PDeCAT" });
    } else {
      list.push({ colour: "#464646", label: "indp." });
    }
    return list;
  });

  registerPeople(["clara_ponsati"], function (Q) {
    var list = [{ colour: "#464646", label: "indp." }];
    if (Q.jxsi_formed) list.push({ colour: "jxsi", label: "JxSí" });
    if (Q.jxcat_formed) list.push({ colour: "jxcat", label: "JxCat" });
    return list;
  });

  registerPeople(
    ["boi_ruiz", "francesc_xavier_mena", "jaume_giro"],
    fixedAffiliation("#464646", "indp."),
  );

  registerPeople(
    [
      "eva_granados",
      "antoni_castells",
      "david_perez_ibanez",
      "salvador_illa",
      "esther_niubo",
      "ferran_pedret",
      "carles_marti_jufresa",
    ],
    fixedAffiliation("psc", "PSC"),
  );

  registerPeople(["jaume_collboni"], function (Q) {
    var list = [{ colour: "psc", label: "PSC" }];
    return list;
  });

  registerPeople(["xavier_sabate"], function (Q) {
    var list = [{ colour: "psc", label: "PSC" }];
    if (Q.year >= 2019) list.push({ colour: "psc", label: "Unitat per Flix" });
    return list;
  });

  registerPeople(["jordi_marti"], function (Q) {
    var list = [{ colour: "psc", label: "PSC" }];
    if (Q.year >= 2015) list[0].note = "former";
    if (Q.year >= 2019 && Q.bcomu_local_barcelona_support > 0)
      list.push({ colour: "bcomu", label: "BComú" });
    return list;
  });

  registerPeople(
    [
      "josep_huguet",
      "manel_balcells",
      "alba_verges",
      "josep_bargallo",
      "josep_gonzalez_cambray",
      "meritxell_serret",
      "juli_fernandez",
      "anna_simo",
      "lluis_salvado",
      "bernat_sole",
      "montserrat_fornells",
    ],
    function (Q) {
      var list = [{ colour: "erc", label: "ERC" }];
      if (Q.jxsi_formed && Q.erc_in_jxsi)
        list.push({ colour: "jxsi", label: "JxSí" });
      if (Q.jxcat_formed && Q.erc_in_jxcat)
        list.push({ colour: "jxcat", label: "JxCat" });
      return list;
    },
  );

  registerPeople(["joan_ignasi_elena"], function (Q) {
    var list = [{ colour: "psc", label: "PSC" }];
    if (Q.year > 2014 || (Q.year === 2014 && Q.month >= 9))
      list[0].note = "former";
    if (
      Q.interior_minister === "Joan Ignasi Elena" ||
      Q.parlament_coalition_proposal_interior_name === "Joan Ignasi Elena"
    )
      list.push({ colour: "erc", label: "ERC" });
    return list;
  });

  registerPeople(["toni_comin"], function (Q) {
    var list = [{ colour: "psc", label: "PSC" }];
    if (Q.year >= 2014) list[0].note = "former";
    if (Q.jxsi_formed) list.push({ colour: "jxsi", label: "JxSí" });
    if (Q.jxcat_formed && Q.year >= 2019)
      list.push({ colour: "jxcat", label: "JxCat" });
    return list;
  });

  registerPeople(["gerardo_pisarello"], function (Q) {
    var list = [];
    if (Q.bcomu_local_barcelona_support > 0)
      list.push({ colour: "bcomu", label: "BComú" });
    if (Q.ecp_formed) list.push({ colour: "ecp", label: "ECP" });
    return list;
  });

  registerPeople(
    ["marc_vidal", "laura_massana", "dolors_camats"],
    fixedAffiliation("icv", "ICV-EUiA"),
  );

  registerPeople(["hortensia_grau"], function (Q) {
    var list = [{ colour: "icv", label: "ICV-EUiA" }];
    if (Q.csqp_formed) list.push({ colour: "csqp", label: "CSQP" });
    return list;
  });

  registerPeople(["david_cid_colomer", "marta_ribas_frias"], function (Q) {
    var list = [{ colour: "icv", label: "ICV-EUiA" }];
    if (Q.csqp_formed) list.push({ colour: "csqp", label: "CSQP" });
    if (Q.cecp_formed) list.push({ colour: "cecp", label: "CECP" });
    return list;
  });

  registerPeople(["josep_vendrell"], function (Q) {
    var list = [{ colour: "icv", label: "ICV-EUiA" }];
    if (Q.ecp_formed) list.push({ colour: "ecp", label: "ECP" });
    return list;
  });

  registerPeople(["jessica_albiach"], function (Q) {
    var list = [];
    if (Q.podemos_surged) list.push({ colour: "podemos", label: "Podem" });
    if (Q.csqp_formed) list.push({ colour: "csqp", label: "CSQP" });
    if (Q.cecp_formed) list.push({ colour: "cecp", label: "CECP" });
    if (Q.ecp_formed) list.push({ colour: "ecp", label: "ECP" });
    return list;
  });

  registerPeople(["joan_mena"], function (Q) {
    var list = [{ colour: "icv", label: "EUiA" }];
    if (Q.ecp_formed) list.push({ colour: "ecp", label: "ECP" });
    if (Q.cecp_formed) list.push({ colour: "cecp", label: "CECP" });
    return list;
  });

  registerPeople(
    [
      "carlos_carrizosa",
      "jose_manuel_villegas",
      "carlos_sanchez",
      "jorge_soler",
      "susana_beltran",
      "jose_maria_espejo_saavedra",
      "joan_garcia",
      "lorena_roldan",
      "sergio_sanz",
    ],
    fixedAffiliation("cs", "Cs"),
  );

  registerPeople(["carina_mejias"], function () {
    return [
      { colour: "pp", label: "PP", note: "former" },
      { colour: "cs", label: "Cs" },
    ];
  });

  registerPeople(
    [
      "alejandro_fernandez",
      "manuel_reyes",
      "alberto_villagrasa",
      "angels_olmedo",
      "elisa_de_mata",
      "santi_rodriguez",
      "daniel_serrano",
      "tomas_castells",
      "alberto_fernandez_diaz",
      "josep_bou",
    ],
    function () {
      return [
        { colour: "pp", label: "PP" },
        { colour: "ppc", label: "PPC" },
      ];
    },
  );

  registerPeople(["enric_millo"], function () {
    return [
      { colour: "unio", label: "UDC", note: "former" },
      { colour: "pp", label: "PP" },
      { colour: "ppc", label: "PPC" },
    ];
  });

  registerPeople(["antonio_gallego"], function (Q) {
    var list = [{ colour: "pp", label: "PP" }];
    if (Q.vox_active) list[0].note = "former";
    if (Q.vox_active) list.push({ colour: "vox", label: "VOX" });
    return list;
  });

  registerPeople(["juan_garriga"], function (Q) {
    var list = [{ colour: "pxc", label: "PxC" }];
    if (Q.vox_active) list[0].note = "former";
    if (Q.vox_active) list.push({ colour: "vox", label: "VOX" });
    return list;
  });

  registerPeople(
    [
      "alberto_tarradas",
      "maria_elisa_garcia",
      "manuel_acosta",
      "isabel_lazaro",
      "sergio_macian",
      "antonio_ramon_lopez",
    ],
    function (Q) {
      var list = [];
      if (Q.vox_active) list.push({ colour: "vox", label: "VOX" });
      return list;
    },
  );

  registerPeople(["santiago_abascal", "ignacio_garriga"], function (Q) {
    var list = [{ colour: "pp", label: "PP" }];
    if (Q.year >= 2014) list[0].note = "former";
    if (Q.year >= 2014) list.push({ colour: "vox", label: "VOX" });
    return list;
  });

  registerPeople(
    ["sergi_saladie", "quim_arrufat", "pau_juvilla", "julia_de_jodar"],
    fixedAffiliation("#b8a12b", "CUP"),
  );

  registerPeople(["maria_jose_lecha", "anna_saliente"], function (Q) {
    var list = [{ colour: "#b8a12b", label: "CUP" }];
    if (Q.year >= 2015)
      list.push({ colour: "#b8a12b", label: "CUP – Capgirem Barcelona" });
    return list;
  });

  registerPeople(["manuel_valls"], function (Q) {
    var list = [{ colour: "#e3265b", label: "PS" }];
    if (Q.csbcn_leader === "Manuel Valls" || Q.year >= 2019)
      list.push({ colour: "cs", label: "Barcelona pel Canvi – Ciutadans" });
    return list;
  });

  registerPeople(["jordi_graupera"], function (Q) {
    var list = [];
    if (Q.primaries_local_barcelona_support > 0 || Q.year >= 2019)
      list.push({
        colour: "primaries",
        label: "Barcelona és Capital – Primàries",
      });
    return list;
  });

  registerPeople(["jordi_ballart"], function (Q) {
    var list = [{ colour: "psc", label: "PSC" }];
    if (Q.txt_leader === "Jordi Ballart") list[0].note = "former";
    if (Q.txt_leader === "Jordi Ballart")
      list.push({ colour: "txt", label: "Tot per Terrassa" });
    return list;
  });

  registerPeople(["frances_boya_alos"], fixedAffiliation("ua-psc", "UA-PSC"));

  registerPeople(
    ["carles_barrera_sanchez"],
    fixedAffiliation("cda-pna", "CDA-PNA"),
  );

  registerPeople(["rosa_diez"], function () {
    return [
      { colour: "psoe", label: "PSOE", note: "former" },
      { colour: "upyd", label: "UPyD" },
    ];
  });

  registerPeople(["yolanda_diaz"], function (Q) {
    var list = [{ colour: "iu", label: "Esquerda Unida" }];
    if (Q.iu_in_up) list.push({ colour: "up", label: "UP" });
    return list;
  });

  registerPeople(
    ["inigo_urkullu", "andoni_ortuzar"],
    fixedAffiliation("pnv", "EAJ-PNV"),
  );

  registerPeople(
    ["laura_mintegi", "maddalen_iriarte", "arnaldo_otegi"],
    fixedAffiliation("ehbildu", "EH Bildu"),
  );

  registerPeople(["maite_aristegi"], fixedAffiliation("amaiur", "Amaiur"));

  registerPeople(["uxue_barkos"], fixedAffiliation("gbai", "Geroa Bai"));

  registerPeople(
    ["yolanda_barcina", "javier_esparza"],
    fixedAffiliation("upn", "UPN"),
  );

  registerPeople(["sergio_sayas"], function (Q) {
    var list = [{ colour: "upn", label: "UPN" }];
    if (Q.spa_nsuma_formed) list.push({ colour: "nsuma", label: "NA+" });
    return list;
  });

  registerPeople(
    ["paulino_rivero", "fernando_clavijo"],
    fixedAffiliation("cc", "CC-PNC"),
  );

  registerPeople(["joan_baldovi"], fixedAffiliation("compromis", "Compromís"));

  registerPeople(
    ["biel_barcelo", "miquel_ensenyat"],
    fixedAffiliation("mes", "MÉS"),
  );

  registerPeople(
    ["francisco_jorquera", "ana_ponton"],
    fixedAffiliation("bng", "BNG"),
  );

  registerPeople(["francisco_alvarez_cascos"], function () {
    return [
      { colour: "pp", label: "PP", note: "former" },
      { colour: "fac", label: "FAC" },
    ];
  });

  registerPeople(
    ["cristina_coto", "carmen_moriyon"],
    fixedAffiliation("fac", "FAC"),
  );

  registerPeople(["miguel_angel_revilla"], fixedAffiliation("prc", "PRC"));

  registerPeople(["tomas_guitarte"], fixedAffiliation("te", "¡TE!"));

  registerPeople(["jose_ignacio_wert"], function () {
    return [
      { colour: "#464646", label: "UCD", note: "former" },
      { colour: "#464646", label: "PDP", note: "former" },
      { colour: "#464646", label: "indp." },
    ];
  });

  registerPeople(["luis_barcenas"], function () {
    return [{ colour: "pp", label: "PP", note: "former" }];
  });

  var api = { allegiances: allegiances };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api; // Vite / vitest
  } else {
    window.RTI_ALLEGIANCES = api; // the old shell: no bundler, script tag only
  }
})();
