// Appended to sts-wasm/src/lib.rs by patch.py. Available only to cargo test, not to the web app.
#[cfg(test)]
mod lab_public_fixture {
    use super::*;
    use sts_core::{cards::CardId,combat::{Combat,CombatConfig},relics::{RelicState,RelicId}};
    fn setup() -> Session {
        let mut s=Session::new(RunConfig::new(77));
        let mut c=Combat::new(&CombatConfig::silent(77,"Jaw Worm")).unwrap();
        c.hand.clear(); c.draw_pile.clear(); c.discard_pile.clear(); c.energy=20;
        for id in [CardId::StrikeG,CardId::DefendG,CardId::Neutralize] {let card=c.new_card(id); c.draw_pile.push(card);}
        s.run.combat=Some(Box::new(c)); s.run.screen=Screen::Combat; s
    }
    fn top(s:&Session)->Vec<String>{s.view()["public_combat"]["known_draw_top"].as_array().unwrap().iter().map(|v|v["id"].as_str().unwrap().to_owned()).collect()}
    #[test] fn frozen_eye_is_an_observation_gate(){let mut s=setup();assert!(top(&s).is_empty());s.run.combat.as_mut().unwrap().player.relics.push(RelicState::new(RelicId::FrozenEye));assert_eq!(top(&s),vec!["Neutralize","Defend_G","Strike_G"]);s.run.combat.as_mut().unwrap().player.relics.retain(|r|r.id!=RelicId::FrozenEye);assert!(top(&s).is_empty());}
    #[test] fn setup_draw_shuffle(){let mut s=setup();let c=s.run.combat.as_mut().unwrap();for id in [CardId::Setup,CardId::DefendG] {let card=c.new_card(id);c.hand.push(card);}c.step(&PlayerAction::PlayCard{hand_index:0,target:None}).unwrap();assert_eq!(top(&s),vec!["Defend_G"]);let c=s.run.combat.as_mut().unwrap();let back=c.new_card(CardId::Backflip);c.hand.push(back);c.step(&PlayerAction::PlayCard{hand_index:0,target:None}).unwrap();assert!(top(&s).is_empty());assert!(s.run.combat.as_ref().unwrap().hand.iter().any(|c|c.id==CardId::DefendG));}
    #[test] fn shuffle_invalidates_public_top(){let mut s=setup();let c=s.run.combat.as_mut().unwrap();for id in [CardId::Setup,CardId::DefendG]{let card=c.new_card(id);c.hand.push(card);}c.step(&PlayerAction::PlayCard{hand_index:0,target:None}).unwrap();assert_eq!(top(&s).len(),1);let c=s.run.combat.as_mut().unwrap();let reboot=c.new_card(CardId::Reboot);c.hand.push(reboot);c.step(&PlayerAction::PlayCard{hand_index:0,target:None}).unwrap();assert!(top(&s).is_empty());}
}
