"""Knowledge base for the Category Theory Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "category_theory": (
        "Category theory studies mathematical structures through objects, morphisms, "
        "composition, identity maps, and universal properties. It emphasizes relationships "
        "between structures rather than internal element-level descriptions."
    ),
    "category": (
        "A category consists of objects, morphisms between objects, identity morphisms, "
        "and associative composition of morphisms."
    ),
    "object": (
        "An object is an abstract entity in a category. Its internal structure is usually "
        "not directly examined; it is understood through morphisms."
    ),
    "morphism": ("A morphism, or arrow, is a structure-preserving map from one object to another."),
    "identity_morphism": (
        "Every object A has an identity morphism id_A: A -> A that acts neutrally under composition."
    ),
    "composition": ("If f: A -> B and g: B -> C, their composition g∘f: A -> C is defined."),
    "associativity": (
        "Morphism composition is associative: h∘(g∘f)=(h∘g)∘f whenever the compositions are defined."
    ),
    "isomorphism": (
        "An isomorphism is a morphism f: A -> B with an inverse g: B -> A such that g∘f=id_A and f∘g=id_B."
    ),
    "monomorphism": (
        "A monomorphism is a left-cancellable morphism. In Set, monomorphisms are injective functions."
    ),
    "epimorphism": (
        "An epimorphism is a right-cancellable morphism. In Set, epimorphisms are surjective functions."
    ),
    "functor": (
        "A functor maps objects to objects and morphisms to morphisms while preserving identities and composition."
    ),
    "natural_transformation": (
        "A natural transformation maps one functor to another using component morphisms that satisfy naturality squares."
    ),
    "product": (
        "A product is an object with projection maps satisfying a universal property. In Set, it corresponds to Cartesian product."
    ),
    "coproduct": ("A coproduct is the categorical dual of product. In Set, it corresponds to disjoint union."),
    "initial_object": ("An initial object has a unique morphism from it to every object."),
    "terminal_object": ("A terminal object has a unique morphism from every object to it."),
    "limit": ("A limit is a universal cone over a diagram. Products, pullbacks, and terminal objects are examples."),
    "colimit": (
        "A colimit is a universal cocone under a diagram. Coproducts, pushouts, and initial objects are examples."
    ),
    "adjunction": (
        "An adjunction is a pair of functors F and G with a natural correspondence Hom(F(A),B) ≅ Hom(A,G(B))."
    ),
    "monad": (
        "A monad is an endofunctor with unit and multiplication satisfying associativity and identity laws."
    ),
    "duality": ("Duality reverses all arrows in a categorical statement, producing a dual statement."),
    "commutative_diagram": (
        "A commutative diagram is a diagram where all directed paths with the same start and end object give the same morphism."
    ),
    "cone": ("A cone is an object with morphisms into a diagram, compatible with the diagram's arrows."),
    "cocone": ("A cocone is dual to a cone: it has morphisms from a diagram into a single object."),
}

RELATED: dict[str, list[str]] = {
    "definition": ["category_theory", "category", "morphism"],
    "identity_check": ["identity_morphism", "composition"],
    "composition_check": ["composition", "associativity"],
    "associativity_check": ["associativity", "composition"],
    "isomorphism_check": ["isomorphism", "identity_morphism"],
    "dual_concept": ["duality"],
    "functor_mapping_packet": ["functor", "composition", "identity_morphism"],
    "natural_transformation_packet": ["natural_transformation", "commutative_diagram"],
    "product_cone_packet": ["product", "cone", "limit"],
    "coproduct_cocone_packet": ["coproduct", "cocone", "colimit"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "category_theory"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
