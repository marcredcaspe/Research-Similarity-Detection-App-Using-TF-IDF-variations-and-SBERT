"""
CCIS research taxonomy.

Studies are classified on **two independent axes**:

- **Domain** -- the problem area the work serves: agriculture, health, education,
  and so on. This is the "research field" the trend statistics report on.
- **Technique** -- the technology used to solve it: computer vision, NLP, IoT,
  and so on.

Why two axes rather than one
---------------------------
A single combined list does not survive contact with a real archive. "Rice Leaf
Disease Classification Using Convolutional Neural Networks" is an agriculture
study *and* a computer vision study; forcing a choice between the two loses
whichever is not picked, and in practice the technique wins because method
vocabulary ("convolutional", "classification", "accuracy") is far denser in an
abstract than domain vocabulary.

Splitting the axes also produces the more interesting statistic. Knowing that
agriculture is 29% of the archive is useful; knowing that agriculture research is
dominated by computer vision while health research is dominated by predictive
modelling is the kind of observation a thesis can actually build on.

How classification works
------------------------
Each entry carries a *descriptor* -- a passage written in the vocabulary that work
of that kind uses. Classification runs the descriptor through the same TF-IDF and
SBERT similarity the comparison engine uses, so a panel can ask why a study was
placed in a field and be shown the same per-term evidence the comparison screen
shows.

Descriptors are written to survive preprocessing: they use domain nouns rather
than academic register, because words like "study", "propose" and "results" are
stripped as stop words before anything is scored.

Adding or changing an entry
---------------------------
Edit the list below and run::

    python manage.py classify_fields --force

The API, the statistics and the interface all read this file, so nothing else
needs to change.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field

#: Axis identifiers.
AXIS_DOMAIN = 'domain'
AXIS_TECHNIQUE = 'technique'


@dataclass(frozen=True)
class TaxonomyEntry:
    """One field on one axis."""

    #: Stable identifier stored on each record. Never rename in place -- a
    #: rename orphans every record already classified under the old key.
    key: str

    #: Display name.
    label: str

    #: One line, shown under the label.
    summary: str

    #: The passage scored against each study. Longer and more specific is
    #: better: it gives the lexical comparison more distinctive terms to match.
    descriptor: str

    #: High-signal terms, which break ties when a short title carries too few
    #: words for the cosine alone to separate two neighbouring fields.
    anchors: tuple[str, ...] = dataclass_field(default=())

    #: Display colour, kept here so the interface, the charts and the
    #: documentation all name the same colour for a field.
    accent: str = '#f97316'

    def as_dict(self) -> dict:
        return {
            'key': self.key,
            'label': self.label,
            'summary': self.summary,
            'accent': self.accent,
        }


# ══════════════════════════════════════════════════════════════════════
#  DOMAIN -- the problem area. This is the "research field" in the trends.
# ══════════════════════════════════════════════════════════════════════

DOMAIN_FIELDS: tuple[TaxonomyEntry, ...] = (
    TaxonomyEntry(
        key='agriculture',
        label='Agriculture & Environment',
        summary='Farming, fisheries, livestock, natural resources and climate.',
        accent='#84cc16',
        descriptor=(
            'Agriculture farming and the environment. Farmers cooperatives and '
            'smallholder farms growing rice corn vegetable mango and other '
            'crops. Soil moisture nutrient fertilizer irrigation and planting '
            'season. Crop yield harvest ripeness and post harvest handling. '
            'Plant leaf disease pest infestation and weed in the field. '
            'Livestock poultry swine cattle and bee colony. Fishery '
            'aquaculture pond water quality and fish species. Greenhouse '
            'nursery and land suitability. Forest watershed river air quality '
            'pollution rainfall drought and flood affecting rural farming '
            'communities and food production.'
        ),
        anchors=(
            'agriculture', 'agricultural', 'farm', 'farmer', 'farming', 'crop',
            'soil', 'irrigation', 'fertilizer', 'harvest', 'planting',
            'livestock', 'poultry', 'swine', 'cattle', 'aquaculture', 'fish',
            'fishery', 'greenhouse', 'plant', 'rice', 'corn', 'mango',
            'vegetable', 'weed', 'pest', 'yield', 'compost', 'composting',
            'seedling', 'organic', 'produce', 'agri', 'manure', 'silage',
            'forest', 'watershed', 'pollution', 'environmental', 'ecology',
        ),
    ),
    TaxonomyEntry(
        key='health',
        label='Health & Medicine',
        summary='Clinical care, patients, diagnosis and public health.',
        accent='#f43f5e',
        descriptor=(
            'Health medicine and patient care. Hospital clinic health center '
            'and rural health unit serving patients. Physician nurse midwife '
            'pharmacist and caregiver. Diagnosis screening symptom and disease '
            'such as diabetes hypertension tuberculosis stroke cancer dental '
            'caries and retinopathy. Electronic health record medical chart '
            'consultation appointment triage and referral. Medication '
            'prescription dosage pharmacy drug and immunization vaccine. '
            'Patient vital signs heart rate blood pressure rehabilitation '
            'therapy nutrition diet mental wellbeing and elderly care.'
        ),
        anchors=(
            'health', 'medical', 'medicine', 'patient', 'hospital', 'clinic',
            'clinical', 'doctor', 'physician', 'nurse', 'diagnosis',
            'diagnostic', 'disease', 'symptom', 'therapy', 'treatment',
            'medication', 'drug', 'pharmacy', 'vaccine', 'immunization',
            'telemedicine', 'dental', 'cardiac', 'elderly', 'nutrition',
            'rehabilitation', 'wellness', 'epidemic', 'heart', 'cardiac',
            'blood', 'donor', 'donation', 'stethoscope', 'surgical',
            'ambulance', 'maternal', 'infant', 'wound',
        ),
    ),
    TaxonomyEntry(
        key='education',
        label='Education & Academe',
        summary='Schools, students, teaching, learning and academic operations.',
        accent='#f59e0b',
        descriptor=(
            'Education teaching and learning in schools colleges and '
            'universities. Student learner pupil teacher instructor faculty '
            'adviser and registrar. Classroom lecture course subject '
            'curriculum syllabus module and lesson. Enrollment registration '
            'grading grade transcript and academic record. Examination quiz '
            'assessment rubric and academic performance retention dropout and '
            'intervention. Library thesis capstone and academic integrity '
            'plagiarism. Campus attendance scholarship guidance and student '
            'affairs in an educational institution.'
        ),
        anchors=(
            'education', 'educational', 'student', 'learner', 'teacher',
            'instructor', 'faculty', 'school', 'university', 'college',
            'campus', 'classroom', 'curriculum', 'course', 'lecture',
            'enrollment', 'grade', 'grading', 'academic', 'thesis',
            'examination', 'quiz', 'scholarship', 'tutor', 'syllabus',
            'lms', 'teaching', 'pupil',
        ),
    ),
    TaxonomyEntry(
        key='governance',
        label='Government & Public Service',
        summary='Public administration, disaster response and civic services.',
        accent='#0ea5e9',
        descriptor=(
            'Government public service and civic administration. Barangay '
            'municipal city provincial and national agency office serving '
            'residents and citizens. Permit license clearance registration '
            'certificate and public document processing. Disaster risk '
            'reduction evacuation typhoon earthquake fire flood emergency '
            'response rescue and relief distribution to affected families. '
            'Public safety hotline alert dissemination and incident reporting. '
            'Waste collection sanitation water supply street lighting and '
            'utility service delivery to the community and constituents.'
        ),
        anchors=(
            'government', 'barangay', 'municipal', 'municipality', 'city',
            'public', 'citizen', 'resident', 'constituent', 'permit',
            'clearance', 'disaster', 'evacuation', 'emergency', 'rescue',
            'relief', 'typhoon', 'earthquake', 'calamity', 'sanitation',
            'utility', 'civic', 'ordinance', 'welfare',
        ),
    ),
    TaxonomyEntry(
        key='business',
        label='Business, Commerce & Industry',
        summary='Enterprises, trade, operations, finance and manufacturing.',
        accent='#f97316',
        descriptor=(
            'Business commerce enterprise and industry operations. Company '
            'store shop enterprise merchant vendor supplier and customer '
            'client. Sales order purchase invoice billing payment and revenue. '
            'Inventory stock warehouse supply chain logistics procurement and '
            'delivery. Payroll employee attendance human resource and '
            'accounting. Electronic commerce online marketplace product '
            'catalogue pricing and promotion. Manufacturing production line '
            'equipment maintenance and quality control in a factory or small '
            'and medium enterprise.'
        ),
        anchors=(
            'business', 'commerce', 'commercial', 'enterprise', 'company',
            'customer', 'client', 'vendor', 'supplier', 'merchant', 'sale',
            'order', 'invoice', 'billing', 'payment', 'revenue', 'profit',
            'inventory', 'stock', 'warehouse', 'logistic', 'procurement',
            'payroll', 'employee', 'accounting', 'marketplace', 'retail',
            'manufacturing', 'factory',
        ),
    ),
    TaxonomyEntry(
        key='transport',
        label='Transport & Urban Mobility',
        summary='Traffic, vehicles, commuting, routing and smart-city movement.',
        accent='#6366f1',
        descriptor=(
            'Transportation traffic and urban mobility. Vehicle car jeepney '
            'bus tricycle motorcycle truck and fleet. Driver commuter '
            'passenger and rider. Road highway intersection lane congestion '
            'and travel time. Route planning navigation waypoint trajectory '
            'and vehicle routing optimization. Parking slot availability toll '
            'terminal and public transport arrival schedule. Global '
            'positioning satellite tracking of moving vehicles across a city. '
            'Ride hailing dispatch delivery rider and last mile movement of '
            'people and goods.'
        ),
        anchors=(
            'transport', 'transportation', 'traffic', 'vehicle', 'driver',
            'commuter', 'passenger', 'jeepney', 'bus', 'tricycle', 'road',
            'highway', 'congestion', 'parking', 'route', 'routing',
            'navigation', 'trajectory', 'terminal', 'dispatch', 'mobility',
            'fleet', 'gps',
        ),
    ),
    TaxonomyEntry(
        key='safety',
        label='Safety, Security & Forensics',
        summary='Crime, surveillance, cyber threats and digital evidence.',
        accent='#dc2626',
        descriptor=(
            'Safety security and protection from harm. Crime incident theft '
            'intrusion trespassing and suspicious behaviour. Surveillance '
            'monitoring guard patrol and alarm. Police security office and '
            'investigator handling digital evidence chain of custody and '
            'forensic examination. Cyber threat attack phishing malware '
            'ransomware and fraud targeting victims and their accounts. '
            'Vulnerability exploit breach and unauthorized access to '
            'confidential records. Identity verification access control and '
            'protection of privacy and sensitive personal information.'
        ),
        anchors=(
            'security', 'safety', 'crime', 'criminal', 'theft', 'intrusion',
            'surveillance', 'police', 'guard', 'forensic', 'evidence',
            'threat', 'attack', 'phishing', 'malware', 'ransomware', 'fraud',
            'vulnerability', 'exploit', 'breach', 'unauthorized', 'privacy',
            'cybersecurity', 'cyberbullying', 'alarm',
        ),
    ),
    TaxonomyEntry(
        key='society',
        label='Society, Culture & Media',
        summary='Social platforms, culture, tourism, language and community life.',
        accent='#ec4899',
        descriptor=(
            'Society culture media and community life. Social media platform '
            'post comment reaction follower and online community discourse. '
            'News article misinformation fake news and public opinion. '
            'Filipino language dialect translation and cultural heritage site '
            'museum festival and tradition. Tourism traveller destination '
            'itinerary and local attraction. Religion sport entertainment '
            'music film and recreation. Household family youth senior citizen '
            'and person with disability participating in community programs '
            'and civic engagement.'
        ),
        anchors=(
            'social', 'society', 'community', 'culture', 'cultural',
            'heritage', 'tourism', 'tourist', 'traveller', 'festival',
            'news', 'misinformation', 'filipino', 'dialect', 'language',
            'entertainment', 'music', 'sport', 'recreation', 'youth',
            'household', 'family', 'disability', 'volunteer',
        ),
    ),
)


# ══════════════════════════════════════════════════════════════════════
#  TECHNIQUE -- the technology used.
# ══════════════════════════════════════════════════════════════════════

TECHNIQUE_FIELDS: tuple[TaxonomyEntry, ...] = (
    TaxonomyEntry(
        key='ml',
        label='Machine Learning & Prediction',
        summary='Predictive models, classifiers and forecasting.',
        accent='#f97316',
        descriptor=(
            'Machine learning predictive modelling and forecasting. Training a '
            'classifier or regression model on a labelled dataset with feature '
            'engineering and cross validation. Decision tree random forest '
            'gradient boosting xgboost support vector machine naive bayes '
            'logistic regression k nearest neighbour and ensemble stacking. '
            'Neural network deep learning architecture with hidden layers and '
            'training epochs. Evaluating accuracy precision recall f1 score '
            'confusion matrix and area under the curve. Clustering '
            'segmentation anomaly detection and time series forecasting of '
            'future values.'
        ),
        anchors=(
            'machine', 'learning', 'model', 'classifier', 'classification',
            'regression', 'prediction', 'predictive', 'forecasting',
            'algorithm', 'training', 'dataset', 'accuracy', 'precision',
            'recall', 'f1', 'boosting', 'xgboost', 'svm', 'bayes', 'forest',
            'clustering', 'neural', 'deep', 'ensemble', 'anomaly',
        ),
    ),
    TaxonomyEntry(
        key='vision',
        label='Computer Vision & Imaging',
        summary='Image and video analysis, detection and recognition.',
        accent='#8b5cf6',
        descriptor=(
            'Computer vision image and video analysis. Convolutional neural '
            'network for image classification object detection semantic '
            'segmentation and localization. Architecture such as yolo '
            'mobilenet resnet efficientnet and transfer learning from '
            'pretrained weights. Camera feed frame capture photograph and '
            'scanned picture. Face recognition facial landmark gesture hand '
            'tracking pose estimation and mask detection. Optical character '
            'recognition of printed and handwritten documents. Image '
            'augmentation annotation bounding box pixel and visual inspection '
            'in real time.'
        ),
        anchors=(
            'vision', 'image', 'imaging', 'visual', 'camera', 'video',
            'photograph', 'cnn', 'convolutional', 'detection', 'recognition',
            'segmentation', 'yolo', 'mobilenet', 'resnet', 'efficientnet',
            'ocr', 'facial', 'frame', 'pixel', 'annotation', 'landmark',
        ),
    ),
    TaxonomyEntry(
        key='nlp',
        label='Language & Text Processing',
        summary='Text mining, sentiment, chatbots and language models.',
        accent='#06b6d4',
        descriptor=(
            'Natural language processing and text analytics. Sentiment '
            'analysis opinion mining and emotion detection from comment '
            'review post and feedback. Text classification topic modelling '
            'keyword extraction named entity recognition and document '
            'similarity. Tokenization lemmatization stemming stop word '
            'removal and corpus preprocessing producing a vocabulary. Term '
            'frequency tf-idf vectorization word embedding bert transformer '
            'and sentence encoder. Chatbot conversational agent question '
            'answering machine translation speech transcription and automatic '
            'summarization of written language.'
        ),
        anchors=(
            'nlp', 'text', 'textual', 'sentiment', 'linguistic', 'language',
            'chatbot', 'bert', 'sbert', 'tokenization', 'lemmatization',
            'corpus', 'tfidf', 'tf-idf', 'embedding', 'semantic', 'lexical',
            'summarization', 'translation', 'transformer', 'speech',
            'vocabulary', 'wordpiece',
        ),
    ),
    TaxonomyEntry(
        key='iot',
        label='IoT, Sensors & Embedded',
        summary='Sensors, microcontrollers, hardware and automation.',
        accent='#14b8a6',
        descriptor=(
            'Internet of things embedded hardware and sensor instrumentation. '
            'Arduino raspberry esp32 microcontroller board gpio pin relay and '
            'circuit. Ultrasonic infrared temperature humidity moisture gas '
            'accelerometer gyroscope and load cell sensor readings. Wireless '
            'sensor network bluetooth low energy beacon rfid tag zigbee lora '
            'and wifi module transmitting telemetry. Actuator servo motor pump '
            'valve and automated switching of equipment. Wearable device edge '
            'computing prototype enclosure calibration and battery power '
            'consumption of deployed hardware.'
        ),
        anchors=(
            'iot', 'sensor', 'arduino', 'raspberry', 'microcontroller',
            'embedded', 'esp32', 'gpio', 'rfid', 'bluetooth', 'zigbee',
            'lora', 'wifi', 'ultrasonic', 'infrared', 'accelerometer',
            'actuator', 'servo', 'relay', 'telemetry', 'wearable',
            'hardware', 'circuit', 'prototype', 'automation', 'robotic',
        ),
    ),
    TaxonomyEntry(
        key='webmobile',
        label='Web & Mobile Systems',
        summary='Web platforms, mobile apps and information systems.',
        accent='#3b82f6',
        descriptor=(
            'Web and mobile application development. Web based portal system '
            'built with django flask laravel php react vue angular nodejs html '
            'css javascript and a rest api with endpoints. Android ios flutter '
            'and cross platform mobile application with offline synchronization '
            'and push notification. Responsive user interface form dashboard '
            'login page and navigation. Management information system handling '
            'records workflow approval and reporting. Software engineering '
            'agile sprint version control deployment and usability testing of '
            'the released application.'
        ),
        anchors=(
            'web', 'website', 'mobile', 'application', 'android', 'ios',
            'flutter', 'django', 'flask', 'laravel', 'php', 'react',
            'angular', 'nodejs', 'javascript', 'api', 'rest', 'portal',
            'platform', 'responsive', 'interface', 'software', 'frontend',
            'backend', 'deployment',
        ),
    ),
    TaxonomyEntry(
        key='data',
        label='Data Management & Analytics',
        summary='Databases, dashboards, reporting and decision support.',
        accent='#eab308',
        descriptor=(
            'Data management databases and analytics reporting. Relational '
            'database schema table normalization primary key index and query '
            'optimization in mysql postgresql or a nosql store such as '
            'mongodb firebase and redis. Create read update delete record '
            'operations transaction and backup. Data warehouse extract '
            'transform load pipeline cleaning and integration of records from '
            'multiple sources. Dashboard chart graph visualization report '
            'summary statistics key performance indicator and decision support '
            'for management monitoring operational data.'
        ),
        anchors=(
            'database', 'mysql', 'postgresql', 'mongodb', 'firebase',
            'nosql', 'query', 'schema', 'record', 'crud', 'warehouse',
            'dashboard', 'visualization', 'chart', 'report', 'reporting',
            'analytics', 'statistic', 'statistical', 'indicator', 'archive',
            'repository', 'metadata',
        ),
    ),
    TaxonomyEntry(
        key='network',
        label='Networks, Cloud & Blockchain',
        summary='Networking, cloud infrastructure and distributed ledgers.',
        accent='#a855f7',
        descriptor=(
            'Computer networks cloud infrastructure and distributed systems. '
            'Network traffic packet flow routing switch router bandwidth '
            'latency throughput and quality of service. Server virtualization '
            'container docker kubernetes load balancing scalability and cloud '
            'hosting provisioning. Blockchain distributed ledger ethereum '
            'smart contract consensus hashing and immutable tamper proof '
            'transaction verification. Peer to peer edge fog computing '
            'microservice architecture message queue and benchmarking system '
            'performance under concurrent load and failure.'
        ),
        anchors=(
            'network', 'networking', 'cloud', 'server', 'router', 'bandwidth',
            'latency', 'throughput', 'packet', 'protocol', 'blockchain',
            'ledger', 'ethereum', 'contract', 'distributed', 'virtualization',
            'container', 'docker', 'scalability', 'microservice',
            'infrastructure', 'decentralized',
        ),
    ),
    TaxonomyEntry(
        key='hci',
        label='HCI, AR/VR & Multimedia',
        summary='Interface design, usability, immersive media and games.',
        accent='#f472b6',
        descriptor=(
            'Human computer interaction interface design and immersive media. '
            'Usability evaluation heuristic analysis system usability scale '
            'questionnaire respondent and user experience testing with '
            'participants. Interface prototype wireframe mockup and design '
            'iteration. Augmented reality virtual reality arcore unity marker '
            'overlay three dimensional model and immersive wayfinding. Game '
            'based learning gamification interactive simulation animation and '
            'multimedia authoring. Accessibility assistive technology screen '
            'reader voice interface and inclusive design for persons with '
            'disability.'
        ),
        anchors=(
            'usability', 'interface', 'interaction', 'experience',
            'augmented', 'virtual', 'reality', 'arcore', 'unity', 'immersive',
            'multimedia', 'animation', 'game', 'gamification', 'simulation',
            'accessibility', 'assistive', 'wireframe', 'mockup', 'prototype',
            'heuristic', 'respondent',
        ),
    ),
)


# ══════════════════════════════════════════════════════════════════════
#  Registry
# ══════════════════════════════════════════════════════════════════════

AXES: dict[str, tuple[TaxonomyEntry, ...]] = {
    AXIS_DOMAIN: DOMAIN_FIELDS,
    AXIS_TECHNIQUE: TECHNIQUE_FIELDS,
}

AXIS_LABELS: dict[str, str] = {
    AXIS_DOMAIN: 'Research domain',
    AXIS_TECHNIQUE: 'Technology used',
}

#: Key -> entry, per axis.
ENTRY_BY_KEY: dict[str, dict[str, TaxonomyEntry]] = {
    axis: {entry.key: entry for entry in entries}
    for axis, entries in AXES.items()
}

#: Used when nothing matches with enough confidence. Deliberately not a real
#: field: forcing every study into the nearest bucket would make the statistics
#: look more authoritative than the evidence supports.
UNCLASSIFIED = 'unclassified'
UNCLASSIFIED_LABEL = 'Unclassified'
UNCLASSIFIED_ACCENT = '#78716c'


def entries_for(axis: str) -> tuple[TaxonomyEntry, ...]:
    """Every entry on an axis."""
    try:
        return AXES[axis]
    except KeyError:
        raise ValueError(
            f'Unknown taxonomy axis {axis!r}. Valid axes: {", ".join(AXES)}.'
        ) from None


def label_for(key: str, axis: str = AXIS_DOMAIN) -> str:
    """Display label for a stored key, tolerating unknown or blank values."""
    if not key or key == UNCLASSIFIED:
        return UNCLASSIFIED_LABEL
    entry = ENTRY_BY_KEY.get(axis, {}).get(key)
    return entry.label if entry else key


def accent_for(key: str, axis: str = AXIS_DOMAIN) -> str:
    """Display colour for a stored key."""
    if not key or key == UNCLASSIFIED:
        return UNCLASSIFIED_ACCENT
    entry = ENTRY_BY_KEY.get(axis, {}).get(key)
    return entry.accent if entry else UNCLASSIFIED_ACCENT


def describe_axis(axis: str) -> list[dict]:
    """One axis as the API returns it."""
    return [entry.as_dict() for entry in entries_for(axis)]


def describe_taxonomy() -> dict:
    """The whole taxonomy as the API returns it."""
    return {
        axis: {
            'label': AXIS_LABELS[axis],
            'fields': describe_axis(axis),
        }
        for axis in AXES
    }
