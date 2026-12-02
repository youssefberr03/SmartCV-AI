
from .section_models import SectionType


SECTION_HEADINGS = {
    SectionType.SUMMARY: {
        "en": [
            "Summary",
            "Professional Summary",
            "Career Summary",
            "Executive Summary",
            "Profile",
            "Professional Profile",
            "Personal Profile",
            "Objective",
            "Career Objective",
            "Professional Objective",
            "About Me",
            "Personal Statement",
            "Career Highlights",
            "Summary of Qualifications",
            "Professional Overview"
        ],
        "fr": [
            "Profil",
            "Profil professionnel",
            "Résumé",
            "Résumé professionnel",
            "Présentation",
            "À propos",
            "À propos de moi",
            "Objectif",
            "Objectif professionnel",
            "Synthèse professionnelle"
        ]
    },

    SectionType.EXPERIENCE: {
        "en": [
            "Experience",
            "Work Experience",
            "Professional Experience",
            "Employment Experience",
            "Employment History",
            "Work History",
            "Career History",
            "Relevant Experience",
            "Professional Background",
            "Career Experience",
            "Employment",
            "Work History and Experience",
            "Internships",
            "Professional Employment",
            "Previous Employment"
        ],
        "fr": [
            "Expérience",
            "Expériences",
            "Expérience professionnelle",
            "Expériences professionnelles",
            "Parcours professionnel",
            "Historique professionnel",
            "Expérience de travail",
            "Expériences de travail",
            "Stages",
            "Stages professionnels"
        ]
    },

    SectionType.EDUCATION: {
        "en": [
            "Education",
            "Academic Background",
            "Educational Background",
            "Academic Qualifications",
            "Education and Training",
            "Academic History",
            "Degrees",
            "Qualifications",
            "Academic Education",
            "Educational Qualifications"
        ],
        "fr": [
            "Formation",
            "Formations",
            "Formation académique",
            "Formations académiques",
            "Parcours académique",
            "Études",
            "Diplômes",
            "Diplômes et formations",
            "Formation initiale",
            "Formation et éducation",
            "Parcours scolaire"
        ]
    },

    SectionType.SKILLS: {
        "en": [
            "Skills",
            "Technical Skills",
            "Professional Skills",
            "Core Skills",
            "Key Skills",
            "Core Competencies",
            "Competencies",
            "Computer Skills",
            "IT Skills",
            "Software Skills",
            "Hard Skills",
            "Soft Skills",
            "Technical Proficiencies",
            "Technical Expertise",
            "Areas of Expertise",
            "Skills and Abilities",
            "Skills and Qualifications",
            "Tools and Technologies",
            "Technologies",
            "Technical Stack",
            "Technology Stack",
            "Skill Highlights",
            "Highlights",
            "Key Competencies",
            "Computer Proficiency",
            "Technical Knowledge"
        ],
        "fr": [
            "Compétences",
            "Compétences techniques",
            "Compétences professionnelles",
            "Compétences clés",
            "Compétences informatiques",
            "Compétences personnelles",
            "Compétences comportementales",
            "Compétences linguistiques et techniques",
            "Savoir-faire",
            "Savoir-être",
            "Expertise technique",
            "Outils et technologies",
            "Technologies",
            "Stack technique",
            "Connaissances informatiques",
            "Connaissances techniques"
        ]
    },

    SectionType.LANGUAGES: {
        "en": [
            "Languages",
            "Language Skills",
            "Language Proficiency",
            "Spoken Languages",
            "Foreign Languages"
        ],
        "fr": [
            "Langues",
            "Langues étrangères",
            "Langues parlées",
            "Compétences linguistiques",
            "Connaissances linguistiques"
        ]
    },

    SectionType.CERTIFICATIONS: {
        "en": [
            "Certifications",
            "Certificates",
            "Professional Certifications",
            "Licenses and Certifications",
            "Licenses",
            "Professional Licenses",
            "Training and Certifications"
        ],
        "fr": [
            "Certifications",
            "Certificats",
            "Certifications professionnelles",
            "Habilitations",
            "Licences et certifications",
            "Formations et certifications"
        ]
    },

    SectionType.PROJECTS: {
        "en": [
            "Projects",
            "Personal Projects",
            "Academic Projects",
            "Professional Projects",
            "Selected Projects",
            "Technical Projects",
            "Relevant Projects",
            "Portfolio"
        ],
        "fr": [
            "Projets",
            "Projets personnels",
            "Projets académiques",
            "Projets professionnels",
            "Projets techniques",
            "Projets universitaires",
            "Réalisations",
            "Portfolio"
        ]
    },

    SectionType.INTERESTS: {
        "en": [
            "Interests",
            "Hobbies",
            "Personal Interests",
            "Hobbies and Interests",
            "Activities and Interests",
            "Leisure Activities"
        ],
        "fr": [
            "Centres d'intérêt",
            "Centres d’intérêts",
            "Centre d'intérêt",
            "Loisirs",
            "Passions",
            "Activités personnelles",
            "Activités extra-professionnelles"
        ]
    },

    SectionType.CONTACT: {
        "en": [
            "Contact",
            "Contact Information",
            "Personal Information",
            "Contact Details"
        ],
        "fr": [
            "Contact",
            "Coordonnées",
            "Informations personnelles",
            "Informations de contact"
        ]
    },

    SectionType.AWARDS: {
        "en": [
            "Awards",
            "Honors",
            "Honors and Awards",
            "Achievements",
            "Awards and Achievements",
            "Accomplishments",
            "Recognition"
        ],
        "fr": [
            "Distinctions",
            "Récompenses",
            "Prix et distinctions",
            "Prix",
            "Réussites"
        ]
    },

    SectionType.PUBLICATIONS: {
        "en": [
            "Publications",
            "Research Publications",
            "Scientific Publications",
            "Research"
        ],
        "fr": [
            "Publications",
            "Publications scientifiques",
            "Travaux de recherche",
            "Recherche"
        ]
    },

    SectionType.VOLUNTEERING: {
        "en": [
            "Volunteering",
            "Volunteer Experience",
            "Volunteer Work",
            "Community Service",
            "Community Involvement"
        ],
        "fr": [
            "Bénévolat",
            "Expérience bénévole",
            "Activités associatives",
            "Engagement associatif",
            "Engagement bénévole"
        ]
    },

    SectionType.REFERENCES: {
        "en": [
            "References",
            "Professional References"
        ],
        "fr": [
            "Références",
            "Références professionnelles"
        ]
    },

    SectionType.ADDITIONAL_INFORMATION: {
        "en": [
            "Additional Information",
            "Other Information",
            "Additional Details",
            "Miscellaneous",
            "Supplementary Information"
        ],
        "fr": [
            "Informations complémentaires",
            "Informations supplémentaires",
            "Autres informations",
            "Divers",
            "Renseignements complémentaires"
        ]
    },

    SectionType.AFFILIATIONS: {
        "en": [
            "Affiliations",
            "Professional Affiliations",
            "Memberships",
            "Professional Memberships",
            "Professional Associations"
        ],
        "fr": [
            "Affiliations",
            "Affiliations professionnelles",
            "Associations professionnelles",
            "Adhésions professionnelles"
        ]
    }
}
