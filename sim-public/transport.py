"""Apply the v4 public-section transport and reuse each view's screen for labels."""
from pathlib import Path


def transport(root, change):
    observe = root / 'crates/sts-core/src/run/observe.rs'
    change(observe, [
        ('''    pub fn observe(&self) -> RunObservation {
        let screen = match &self.screen {''', '''    pub fn observe_screen(&self) -> ScreenView {
        match &self.screen {''', 1),
        ('''        };
        let map = self
            .map
            .rows
            .iter()
            .flatten()
            .filter(|n| !n.edges.is_empty() || !n.parents.is_empty())
            .map(|n| MapNodeView { x: n.x, y: n.y, room: n.room, edges: n.edges.clone(), emerald: n.has_emerald_key })
            .collect();
        RunObservation {''', '''        }
    }

    pub fn public_map_nodes(&self) -> impl Iterator<Item = &super::map::MapNode> {
        self.map.rows.iter().flatten().filter(|n| !n.edges.is_empty() || !n.parents.is_empty())
    }

    pub fn observe(&self) -> RunObservation {
        self.observe_sections(true, true)
    }

    /// The same observation with optional bulk sections left empty for transport.
    pub fn observe_sections(&self, include_map: bool, include_deck: bool) -> RunObservation {
        let screen = self.observe_screen();
        let map = if include_map {
            self.public_map_nodes().map(|n| MapNodeView {
                x: n.x, y: n.y, room: n.room, edges: n.edges.clone(), emerald: n.has_emerald_key,
            }).collect()
        } else { Vec::new() };
        RunObservation {''', 1),
        ('deck: self.deck.iter().map(DeckCard::of).collect(),',
         'deck: if include_deck { self.deck.iter().map(DeckCard::of).collect() } else { Vec::new() },', 1),
    ])
    wasm = root / 'crates/sts-wasm/src/lib.rs'
    flags = '''#[derive(Clone, Copy, PartialEq, Eq)]
struct PublicCard {
    id: &'static str,
    target: sts_core::cards::CardTarget,
    exhaust: bool,
    ethereal: bool,
    retain: bool,
    innate: bool,
    bottled: bool,
    base_cost: i32,
    cost_now: i32,
    times_upgraded: i32,
}

impl PublicCard {
    fn of(c: &sts_core::cards::Card) -> Self {
        Self { id: c.data().java_id, target: c.target(), exhaust: c.exhaust || c.exhaust_on_use_once,
               ethereal: c.ethereal, retain: c.retain || c.self_retain, innate: c.innate, bottled: c.bottled,
               base_cost: c.cost, cost_now: if c.free_to_play_once && c.cost_for_turn >= 0 { 0 } else { c.cost_for_turn },
               times_upgraded: c.times_upgraded }
    }
}

fn public_card(c: &sts_core::cards::Card) -> Value {
    let c = PublicCard::of(c);
    json!({"id": c.id, "target": c.target, "exhaust": c.exhaust,
           "ethereal": c.ethereal, "retain": c.retain, "innate": c.innate, "bottled": c.bottled,
           "base_cost": c.base_cost, "cost_now": c.cost_now, "times_upgraded": c.times_upgraded})
}
'''
    cache = Path(__file__).with_name('transport.rs').read_text(encoding='utf8')
    change(wasm, [
        ('//! - `view`: the current position.', '''//! - `public_delta: true` on `new_run` or `step` negotiates a public-section baseline.
//!   Only an opted-in `step` can omit `obs.map` and/or the pair `obs.deck`, `deck_flags`;
//!   omission means reuse the prior section. Other view-returning commands are full.
//! - `view`: the current position.''', 1),
        ('use sts_core::run::observe::{RewardView, ScreenView};',
         'use sts_core::run::observe::{MapNodeView, RewardView, RunObservation, ScreenView};', 1),
        ('    left_rewards: Vec<bool>,', '    left_rewards: Vec<bool>,\n    public_sections: PublicSections,', 1),
        ('                  skip_keys: Vec::new(), left_rewards: Vec::new() }',
         '                  skip_keys: Vec::new(), left_rewards: Vec::new(), public_sections: PublicSections::default() }', 1),
        ('''    let o = run.observe();
    let potions = potions_now(run);''', '''    describe_screen(run, a, None)
}

fn describe_screen(run: &Run, a: &RunAction, observed: Option<&ScreenView>) -> String {
    let fallback = std::cell::OnceCell::new();
    let screen = || observed.unwrap_or_else(|| fallback.get_or_init(|| run.observe_screen()));
    let potions = potions_now(run);''', 1),
        ('match &o.screen {', 'match screen() {', 8),
        ('''fn public_card(c: &sts_core::cards::Card) -> Value {
    json!({"id": c.data().java_id, "target": format!("{:?}", c.target()), "exhaust": c.exhaust || c.exhaust_on_use_once,
           "ethereal": c.ethereal, "retain": c.retain || c.self_retain, "innate": c.innate, "bottled": c.bottled,
           "base_cost": c.cost, "cost_now": if c.free_to_play_once && c.cost_for_turn >= 0 { 0 } else { c.cost_for_turn }, "times_upgraded": c.times_upgraded})
}''', flags.rstrip() + '\n\n' + cache, 1),
        ('''        let legal = if self.run.is_over() { Vec::new() } else { self.run.legal_actions() };
        json!({
            "step": self.cursor,''', '''        self.render_view(self.run.observe(), true, true)
    }

    fn render_view(&self, obs: RunObservation, include_map: bool, include_deck: bool) -> Value {
        let legal = if self.run.is_over() { &[] } else { obs.legal_actions.as_slice() };
        let mut view = json!({
            "step": self.cursor,''', 1),
        ('            "obs": self.run.observe(),\n', '', 1),
        ('            "deck_flags": self.run.deck.iter().map(public_card).collect::<Vec<_>>(),\n', '', 1),
        ('"label":describe(&self.run,a)', '"label":describe_screen(&self.run,a,Some(&obs.screen))', 1),
        ('''        })
    }

    pub fn log(&self) -> Value {''', '''        });
        let mut obs = serde_json::to_value(obs).unwrap();
        let sections = obs.as_object_mut().unwrap();
        if !include_map { sections.remove("map"); }
        if include_deck {
            view["deck_flags"] = Value::Array(self.run.deck.iter().map(public_card).collect());
        } else {
            sections.remove("deck");
        }
        view["obs"] = obs;
        view
    }

    pub fn log(&self) -> Value {''', 1),
        ('    if name == "new_run" {',
         '    let compact = cmd["public_delta"].as_bool() == Some(true);\n    if name == "new_run" {', 1),
        ('''        *session = Some(Session::new(config));
        return Ok(session.as_ref().unwrap().view());''', '''        *session = Some(Session::new(config));
        return Ok(session.as_mut().unwrap().transport_view(compact, false));''', 1),
        ('            let mut v = s.view();', '            let mut v = s.transport_view(false, false);', 1),
        ('    Ok(s.view())\n}', '    Ok(s.transport_view(compact && name == "step", name == "step"))\n}', 1),
    ])
