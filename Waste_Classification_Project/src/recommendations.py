"""
Intelligent Disposal and Recycling Recommendation Engine
Provides comprehensive, contamination-aware disposal guidelines, recycling protocols,
and safety warnings for all 12 municipal solid waste categories.
"""

from typing import Dict, Any

DISPOSAL_RULES = {
    "battery": {
        "title": "Batteries & Accumulators (Hazardous / E-Waste)",
        "recyclable": "Specialized Stream Only (Do NOT place in standard recycling or trash)",
        "recommended_action": "Take to a designated battery drop-off box, retail take-back kiosk, or municipal hazardous waste facility.",
        "preparation_steps": [
            "Tape the terminal contacts of lithium/button-cell batteries with clear tape to prevent short circuits.",
            "Do not puncture, incinerate, or expose batteries to extreme heat.",
            "Store in a cool, dry, non-conductive container prior to drop-off."
        ],
        "contamination_warnings": "CRITICAL FIRE & TOXICITY HAZARD: Never throw into standard household trash or standard curbside recycling. Compactor trucks and sorting conveyor lines can crush batteries, triggering violent thermal runaways, fires, and heavy metal leaching (cadmium, lead, lithium).",
        "bin_color_guidance": "Red / Designated Hazardous Waste Bin or Dedicated Battery Kiosk."
    },
    "biological": {
        "title": "Biological & Organic Waste (Biodegradable)",
        "recyclable": "Compostable (Organic Stream)",
        "recommended_action": "Deposit into municipal green organics bin or backyard composting unit.",
        "preparation_steps": [
            "Remove all plastic packaging, rubber bands, produce stickers, and ties before discarding.",
            "Drain excess liquids to avoid odors and anaerobic decomposition in collection bins.",
            "Wrap in newspaper or certified compostable bags if required by municipal regulations."
        ],
        "contamination_warnings": "Avoid mixing non-biodegradable plastics, treated wood, pet waste (feces), or hazardous chemicals. Meat and dairy may be restricted in some basic backyard compost systems but are accepted in municipal anaerobic digestion facilities.",
        "bin_color_guidance": "Green Organics Bin / Brown Compost Bin."
    },
    "brown-glass": {
        "title": "Brown / Amber Glass (Beverage & Medicine Bottles)",
        "recyclable": "Infinitely Recyclable (Glass Stream)",
        "recommended_action": "Rinse lightly and place in curbside glass recycling bin or neighborhood bottle bank.",
        "preparation_steps": [
            "Rinse out residual beverage, beer, or pharmaceutical liquid.",
            "Remove plastic or metal caps/corks (recycle caps separately with metal/plastic streams).",
            "Labels can typically remain intact as they are burned off in the glass furnace."
        ],
        "contamination_warnings": "Do NOT mix with heat-resistant borosilicate glass (Pyrex), ceramics, window panes, mirrors, crystal, or light bulbs. These have different melting temperatures and ruin entire batches of recycled container glass.",
        "bin_color_guidance": "Brown Glass Bank / Single-Stream Glass Recycling Bin."
    },
    "cardboard": {
        "title": "Corrugated Cardboard & Packaging Boxes",
        "recyclable": "Recyclable (Paper & Cardboard Stream)",
        "recommended_action": "Flatten all boxes and place inside the paper/cardboard recycling cart.",
        "preparation_steps": [
            "Remove packing materials such as polystyrene foam (Styrofoam), bubble wrap, and plastic air pillows.",
            "Peel off heavy plastic shipping tape where possible.",
            "Flatten and break down boxes to conserve bin volume and prevent jamming in collection trucks."
        ],
        "contamination_warnings": "GREASE & MOISTURE CONTAMINATION: Cardboard soiled with food oils, grease (e.g., greasy pizza box bottoms), wax coatings, or mold CANNOT be recycled via pulping mills. Tear off and discard the greasy portion into compost or trash; recycle only the clean dry portions.",
        "bin_color_guidance": "Blue Recycling Cart / Yellow Packaging Bin."
    },
    "clothes": {
        "title": "Textiles & Wearable Garments",
        "recyclable": "Reuse / Donation / Textile Recycling",
        "recommended_action": "If wearable, donate to local charities, thrift stores, or community clothing drives. If torn or unwearable, drop at a dedicated municipal textile recovery collection bank.",
        "preparation_steps": [
            "Ensure garments are clean, washed, and completely dry to avoid mildew during storage.",
            "Bundle matching pairs of items (e.g., gloves, socks) together.",
            "Place inside a secure bag to protect from moisture at donation kiosks."
        ],
        "contamination_warnings": "Do NOT toss clothing into standard curbside recycling bins! Textiles act as 'tanglers' that jam rotating disc screens and conveyor shafts at Material Recovery Facilities (MRFs), halting sorting lines for hours.",
        "bin_color_guidance": "Charity Donation Bin / Dedicated Textile Bank (Never standard curbside bin)."
    },
    "green-glass": {
        "title": "Green Glass (Wine & Beverage Bottles)",
        "recyclable": "Infinitely Recyclable (Glass Stream)",
        "recommended_action": "Rinse lightly and deposit in curbside glass recycling bin or dedicated color-sorted glass container.",
        "preparation_steps": [
            "Rinse away residual wine or soda liquids.",
            "Remove metal crown caps or plastic screw tops.",
            "Keep bottles unbroken where feasible for safer handling."
        ],
        "contamination_warnings": "Keep separated from brown and clear glass if your municipality mandates color-separated cullet sorting. Never mix with drinking glasses, ceramics, porcelain, or light tubes.",
        "bin_color_guidance": "Green Glass Container / Commingled Glass Bin."
    },
    "metal": {
        "title": "Metal Cans, Tins, and Aluminum Packaging",
        "recyclable": "Highly Recyclable (Metal Stream)",
        "recommended_action": "Rinse clean and place in curbside recycling bin.",
        "preparation_steps": [
            "Empty and rinse away food or beverage residue (soup, tuna, soda).",
            "Place detached metal lids inside the can and crimp slightly to keep them together.",
            "Clean aluminum foil and baking trays can be rolled into a ball (at least 5cm diameter) so sorting screens can capture them."
        ],
        "contamination_warnings": "Do NOT place pressurized aerosol cans that are not completely empty, paint cans with wet paint, motor oil canisters, gas cylinders, or wire hangers into the household recycling bin.",
        "bin_color_guidance": "Blue / Yellow Dry Mixed Recyclables Bin."
    },
    "paper": {
        "title": "Clean Office Paper, Newspapers, & Magazines",
        "recyclable": "Recyclable (Paper Fiber Stream)",
        "recommended_action": "Keep clean and dry, deposit into municipal paper recycling container.",
        "preparation_steps": [
            "Keep paper dry and unsoiled.",
            "Remove plastic envelopes, metallic bindings, or heavy plastic wrappers.",
            "Staples and small paperclips are typically acceptable as magnetic separators remove them at paper mills."
        ],
        "contamination_warnings": "NO WET OR GREASY PAPER: Soiled napkins, paper towels, tissues, thermal receipt paper (contains BPA/BPS coatings), and wax/foil laminated paper are non-recyclable in standard fiber pulping.",
        "bin_color_guidance": "Blue Paper Recycling Bin."
    },
    "plastic": {
        "title": "Rigid Plastic Containers & Bottles (PET #1, HDPE #2, PP #5)",
        "recyclable": "Recyclable Subject to Local Polymer Coding",
        "recommended_action": "Empty, rinse, replace cap, and place into curbside plastic recycling bin.",
        "preparation_steps": [
            "Check the Resin Identification Code (RIC #1, #2, #5 are most widely accepted).",
            "Empty all liquids and scrape out thick residues (peanut butter, shampoo, sauces).",
            "Crush bottles to save space, and screw plastic caps back on."
        ],
        "contamination_warnings": "NO SOFT FILM PLASTICS: Plastic shopping bags, chip bags, cling film, and single-use pouches must NOT go into curbside bins (they tangle sorting machinery). Multi-layer metallized plastics are non-recyclable.",
        "bin_color_guidance": "Yellow Packaging Bin / Blue Single-Stream Cart."
    },
    "shoes": {
        "title": "Footwear & Shoes (Leather, Rubber, Fabric)",
        "recyclable": "Reuse / Specialized Footwear Takeback",
        "recommended_action": "Donate pairs in wearable condition to second-hand organizations. For worn-out athletic shoes, seek specialized manufacturer recycling drop-off programs (e.g. Nike Reuse-A-Shoe / ground athletic turf programs).",
        "preparation_steps": [
            "Tie shoes together by their laces to keep pairs intact.",
            "Clean off heavy mud or dirt prior to donation.",
            "Keep completely dry."
        ],
        "contamination_warnings": "Shoes are composite assemblies of rubber, EVA foam, leather, adhesives, and eyelets. They cannot be processed by municipal single-stream recycling facilities and will be treated as residual waste.",
        "bin_color_guidance": "Donation Box / Municipal Shoe Drop-off."
    },
    "trash": {
        "title": "Non-Recyclable Residual Waste",
        "recyclable": "Non-Recyclable (General Landfill / Waste-to-Energy)",
        "recommended_action": "Bag securely and place in the municipal black/grey general refuse cart.",
        "preparation_steps": [
            "Bag items tightly to prevent litter dispersal and pest attraction.",
            "Ensure no hazardous materials (e.g., lithium batteries, corrosive chemicals) are mixed in."
        ],
        "contamination_warnings": "Always check whether an item can be composted, repaired, or taken to a specialty recycler before resorting to general landfill trash.",
        "bin_color_guidance": "Black / Grey Landfill Refuse Cart."
    },
    "white-glass": {
        "title": "White / Clear Glass (Flint Glass Jars & Food Bottles)",
        "recyclable": "Infinitely Recyclable (Glass Stream)",
        "recommended_action": "Rinse clean and place in curbside glass recycling or transparent glass collection point.",
        "preparation_steps": [
            "Rinse out food jams, condiments, and oils.",
            "Remove metal twist-off lids (recycle lid with metal).",
            "Do not smash; intact bottles are much easier to optically sort by color."
        ],
        "contamination_warnings": "Never mix with window glass, mirrors, ceramics, opal glass, drinking glasses, crystal, or laboratory glassware.",
        "bin_color_guidance": "White/Clear Glass Bank / Single-Stream Glass Bin."
    }
}

def get_disposal_recommendation(predicted_class: str, confidence: float, threshold: float = 0.50) -> Dict[str, Any]:
    """
    Returns tailored disposal advice and evaluates confidence threshold.
    """
    cls_key = predicted_class.lower().strip()
    rule = DISPOSAL_RULES.get(cls_key, {
        "title": f"Unknown Category ({cls_key})",
        "recyclable": "Unknown",
        "recommended_action": "Check municipal solid waste directory.",
        "preparation_steps": ["Inspect material for resin codes and hazard labels."],
        "contamination_warnings": "Unknown material classification.",
        "bin_color_guidance": "Consult local waste utility."
    })
    
    is_low_confidence = (confidence < threshold)
    
    if is_low_confidence:
        status_banner = "⚠️ LOW CONFIDENCE WARNING: Classification certainty is below the safety threshold."
        action_note = (
            f"The model predicted '{cls_key}' with only {confidence*100:.1f}% confidence. "
            f"DO NOT rely solely on this automated output. Please manually inspect the material "
            f"composition and local disposal guidelines before sorting."
        )
    else:
        status_banner = "✅ CONFIDENT CLASSIFICATION: Automated sorting protocol active."
        action_note = rule["recommended_action"]
        
    return {
        "class": cls_key,
        "title": rule["title"],
        "confidence_pct": round(confidence * 100, 2),
        "is_low_confidence": is_low_confidence,
        "status_banner": status_banner,
        "recyclability_status": rule["recyclable"],
        "recommended_action": action_note,
        "preparation_steps": rule["preparation_steps"],
        "contamination_warnings": rule["contamination_warnings"],
        "bin_color_guidance": rule["bin_color_guidance"]
    }
