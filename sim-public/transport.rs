// Inserted into sts-wasm/src/lib.rs by transport.py. Cache only public projections.

#[derive(Default)]
struct PublicSections {
    map: Option<Vec<MapNodeView>>,
    deck: Option<Vec<DeckKey>>,
}

// DeckCard::of uses static data (keyed by the public card ID), the upgrade fields
// (including the count for Searing Blow), and these base numbers. Use the same flag
// projection as public_card, not Card equality (which includes hidden instance IDs).
#[derive(Clone, Copy, PartialEq, Eq)]
struct DeckKey {
    id: sts_core::cards::CardId,
    upgraded: bool,
    base_damage: i32,
    base_block: i32,
    base_magic: i32,
    flags: PublicCard,
}

impl DeckKey {
    fn of(c: &sts_core::cards::Card) -> Self {
        Self { id: c.id, upgraded: c.upgraded, base_damage: c.base_damage,
               base_block: c.base_block, base_magic: c.base_magic, flags: PublicCard::of(c) }
    }
}

fn public_map_entry(n: &sts_core::run::map::MapNode) -> (i32, i32, Option<sts_core::run::map::RoomType>, &[(i32, i32)], bool) {
    (n.x, n.y, n.room, &n.edges, n.has_emerald_key)
}

impl Session {
    fn transport_view(&mut self, compact: bool, step: bool) -> Value {
        if !compact {
            // A full reply supersedes the negotiated baseline. An opt-in step after
            // this is full, even if it happens to have the old map or deck.
            self.public_sections = PublicSections::default();
            return self.view();
        }
        let cached = &mut self.public_sections;
        let include_map = !step || !cached.map.as_ref().is_some_and(|map| {
            self.run.public_map_nodes().map(public_map_entry)
                .eq(map.iter().map(|n| (n.x, n.y, n.room, n.edges.as_slice(), n.emerald)))
        });
        let include_deck = !step || !cached.deck.as_ref().is_some_and(|deck| {
            self.run.deck.iter().map(DeckKey::of).eq(deck.iter().copied())
        });
        let obs = self.run.observe_sections(include_map, include_deck);
        if include_map {
            cached.map = Some(obs.map.clone());
        }
        if include_deck {
            cached.deck = Some(self.run.deck.iter().map(DeckKey::of).collect());
        }
        self.render_view(obs, include_map, include_deck)
    }
}

/// Capability marker for JS hosts. Only opted-in step replies can omit public sections.
#[no_mangle]
pub extern "C" fn public_delta_v1() -> u32 { 1 }
