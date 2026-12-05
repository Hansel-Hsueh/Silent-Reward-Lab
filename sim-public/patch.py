"""Apply observation-only patch to a clean spire-engine 420d17b19ec3dd112f3228c1d0770f78b9914bd5 checkout. Python 3."""
from pathlib import Path
import sys
root=Path(sys.argv[1]); core=root/'crates/sts-core/src/combat'
def change(p,edits):
    s=p.read_text(encoding='utf8')
    for old,new,n in edits:
        if s.count(old)!=n: raise ValueError(f'{p}: expected {n} occurrences of {old!r}, got {s.count(old)}')
        s=s.replace(old,new)
    p.write_text(s,encoding='utf8')
change(core/'mod.rs', [('    pub total_discarded_this_turn: i32,','    /// Observation provenance only; length of the publicly known contiguous top of draw.\n    pub lab_known_top: usize,\n    #[serde(default)]\n    pub total_discarded_this_turn: i32,',1),('            total_discarded_this_turn: 0,','            lab_known_top: 0,\n            total_discarded_this_turn: 0,',1)])
# Top is the end of the draw vector. Never recover a known position by comparing card identities
# with a hidden shuffle. Reset on ambiguous mutations; a bottom insertion preserves a known top.
pop='let mut card = self.draw_pile.pop().unwrap();'
change(core/'engine.rs',[('self.draw_pile.clear();','self.lab_known_top = 0; self.draw_pile.clear();',1),(pop,'self.lab_known_top = self.lab_known_top.saturating_sub(1); '+pop,1)])
change(core/'actions.rs',[
 (pop,'self.lab_known_top = self.lab_known_top.saturating_sub(1); '+pop,1),('self.draw_pile.extend(cards);','self.lab_known_top = 0; self.draw_pile.extend(cards);',2),('java_shuffle(&mut self.draw_pile,','self.lab_known_top = 0; java_shuffle(&mut self.draw_pile,',1),('let c = self.draw_pile.remove(','self.lab_known_top = 0; let c = self.draw_pile.remove(',2),('for c in std::mem::take(&mut self.draw_pile)','self.lab_known_top = 0; for c in std::mem::take(&mut self.draw_pile)',1),('ChoicePile::Draw => &mut self.draw_pile,','ChoicePile::Draw => { self.lab_known_top = 0; &mut self.draw_pile },',1),('fn add_to_random_spot(&mut self, c: Card) {','fn add_to_random_spot(&mut self, c: Card) {\n        self.lab_known_top = 0;',1),
 ('self.draw_pile.push(c);','self.lab_known_top = 0; self.draw_pile.push(c);',8),
 ('self.draw_pile.push(card);','self.lab_known_top += 1; self.draw_pile.push(card);',1),
 ('c.reset_attributes();\n        self.lab_known_top = 0; self.draw_pile.push(c);\n    }\n\n    /// A hand card discarded','c.reset_attributes();\n        self.lab_known_top += 1; self.draw_pile.push(c);\n    }\n\n    /// A hand card discarded',1),
 ('let mut c = self.discard_pile.pop().unwrap();\n            c.reset_attributes();\n            self.lab_known_top = 0;','let mut c = self.discard_pile.pop().unwrap();\n            c.reset_attributes();\n            self.lab_known_top += 1;',1),
 *[(f'ChoiceKind::{kind} => {{\n                for mut c in selected {{\n                    c.reset_attributes();\n                    self.lab_known_top = 0;',f'ChoiceKind::{kind} => {{\n                for mut c in selected {{\n                    c.reset_attributes();\n                    self.lab_known_top += 1;',1) for kind in ['PutOnDeck','DiscardToTopOfDeck']]
])
fields='''fn public_card(c: &sts_core::cards::Card) -> Value {
    json!({"id": c.data().java_id, "target": format!("{:?}", c.target()), "exhaust": c.exhaust || c.exhaust_on_use_once,
           "ethereal": c.ethereal, "retain": c.retain || c.self_retain, "innate": c.innate, "bottled": c.bottled,
           "base_cost": c.cost, "cost_now": if c.free_to_play_once && c.cost_for_turn >= 0 { 0 } else { c.cost_for_turn }, "times_upgraded": c.times_upgraded})
}
'''
obs='''            "public_obs_rev": 1,
            "deck_flags": self.run.deck.iter().map(public_card).collect::<Vec<_>>(),
            "public_combat": self.run.combat.as_ref().map(|c| {
                let eye = c.player.has_relic(sts_core::relics::RelicId::FrozenEye);
                let known = if eye { c.draw_pile.len() } else { c.lab_known_top.min(c.draw_pile.len()) };
                json!({"cards_turn": c.player.cards_played_this_turn, "attacks_turn": c.attacks_played_this_turn,
                       "manual_discards_turn": c.total_discarded_this_turn, "cards_combat": c.cards_played_this_combat,
                       "powers_combat": c.powers_played_this_combat, "times_hit": c.player.damaged_this_combat,
                       "last_card_type": c.played_types.last().map(|t| format!("{:?}",t)), "base_energy": c.player.energy_master,
                       "base_hand_size": c.player.master_hand_size, "facing_flipped": c.player_flipped,
                       "hand_flags": c.hand.iter().map(public_card).collect::<Vec<_>>(),
                       "relics": c.player.relics.iter().map(|r| json!({"id":r.id.java_id(), "name":r.id.data().name,"counter":r.counter,"used_up":r.used_up})).collect::<Vec<_>>(),
                       "potions": c.potions.iter().map(|p| p.map(|p| p.java_id())).collect::<Vec<_>>(),
                       "known_source": if eye { "Frozen Eye" } else { "observed placement" },
                       "known_draw_top": c.draw_pile.iter().rev().take(known).map(pile_card).collect::<Vec<_>>() })
            }),
'''
change(root/'crates/sts-wasm/src/lib.rs',[('fn pile_card(c:', fields+'\nfn pile_card(c:',1),('"base_block": c.base_block, "base_magic": c.base_magic})','"base_block": c.base_block, "base_magic": c.base_magic, "public_flags": public_card(c)})',1),('            "potions_now":',obs+'            "potions_now":',1)])
from finish import finish
from transport import transport
finish(root)
transport(root, change)
print('public observation and transport patches applied')
