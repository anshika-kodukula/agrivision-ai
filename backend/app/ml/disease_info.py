"""
Knowledge base for all 38 classes of the PlantVillage dataset.

Each entry provides human-readable crop/disease names plus agronomic
guidance (symptoms, causes, treatment, prevention) and a severity rating
used purely for triage display ("Healthy", "Low", "Moderate", "High").

Class name keys MUST exactly match the training folder / model output
labels used by the PlantVillage-trained `.keras` model, e.g.
"Tomato___Late_blight". If you retrain with a different label set/order,
update CLASS_NAMES in model_loader.py and the keys below accordingly.
"""
from typing import TypedDict, List


class DiseaseInfo(TypedDict):
    crop: str
    disease: str
    is_healthy: bool
    severity: str
    symptoms: List[str]
    causes: List[str]
    treatment: List[str]
    prevention: List[str]


# Ordered exactly as the standard PlantVillage 38-class training split
# (alphabetical by folder name), which is what most public PlantVillage
# `.keras`/`.h5` checkpoints (e.g. the popular Kaggle "New Plant Diseases
# Dataset" split) use as their class_indices order.
CLASS_NAMES: List[str] = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

DISEASE_DB: dict[str, DiseaseInfo] = {
    "Apple___Apple_scab": {
        "crop": "Apple", "disease": "Apple Scab", "is_healthy": False, "severity": "Moderate",
        "symptoms": ["Olive-green to brown velvety spots on leaves", "Dark scabby lesions on fruit skin", "Premature leaf yellowing and drop", "Cracked, deformed fruit in severe cases"],
        "causes": ["Fungus Venturia inaequalis", "Cool, wet spring weather", "Spores overwintering in fallen leaf litter", "Poor air circulation in dense canopies"],
        "treatment": ["Apply a labeled fungicide (captan or myclobutanil) starting at green tip stage", "Remove and destroy infected leaves and fruit", "Prune to improve airflow through the canopy", "Repeat fungicide applications per label through wet spring weather"],
        "prevention": ["Plant scab-resistant apple varieties", "Rake and destroy fallen leaves each autumn", "Avoid overhead irrigation late in the day", "Space and prune trees for good air circulation"],
    },
    "Apple___Black_rot": {
        "crop": "Apple", "disease": "Black Rot", "is_healthy": False, "severity": "High",
        "symptoms": ["Purple-bordered leaf spots that enlarge with concentric rings", "Rotting brown-to-black fruit with concentric rings", "Cankers with reddish-brown bark on limbs", "Mummified fruit remaining on the tree"],
        "causes": ["Fungus Botryosphaeria obtusa", "Infection through wounds, dead wood, or old cankers", "Warm, humid conditions", "Overwintering in mummified fruit and cankers"],
        "treatment": ["Prune out and destroy cankers and dead wood", "Remove mummified fruit from the tree and ground", "Apply captan or thiophanate-methyl fungicide during the growing season", "Disinfect pruning tools between cuts"],
        "prevention": ["Maintain tree vigor with balanced fertilization", "Remove nearby wild or abandoned apple trees", "Practice sanitation by clearing dropped fruit and debris", "Avoid unnecessary wounding of bark"],
    },
    "Apple___Cedar_apple_rust": {
        "crop": "Apple", "disease": "Cedar Apple Rust", "is_healthy": False, "severity": "Moderate",
        "symptoms": ["Bright yellow-orange spots on upper leaf surface", "Orange, tube-like structures on leaf undersides", "Spotted, deformed fruit", "Early defoliation in severe infections"],
        "causes": ["Fungus Gymnosporangium juniperi-virginianae", "Requires both apple and juniper/cedar hosts to complete its life cycle", "Wet spring weather that spreads spores between hosts", "Nearby juniper or eastern red cedar trees"],
        "treatment": ["Apply myclobutanil or propiconazole fungicide from pink bud through petal fall", "Remove galls from nearby juniper/cedar trees before spring", "Remove severely infected leaves where practical", "Continue protective sprays during wet spring periods"],
        "prevention": ["Plant rust-resistant apple cultivars", "Remove or keep distance from juniper/cedar hosts when possible", "Monitor nearby cedars for orange gelatinous galls in spring", "Maintain a preventive fungicide schedule in high-risk areas"],
    },
    "Apple___healthy": {
        "crop": "Apple", "disease": "Healthy", "is_healthy": True, "severity": "Healthy",
        "symptoms": ["Uniform green leaf color", "No lesions, spots, or discoloration", "Normal leaf shape and texture", "Vigorous growth habit"],
        "causes": ["Good growing conditions", "Adequate nutrition and watering", "Effective disease prevention practices"],
        "treatment": ["No treatment needed", "Continue current care routine", "Monitor periodically for early signs of pests or disease"],
        "prevention": ["Maintain balanced fertilization and watering", "Prune annually for airflow", "Scout regularly for early symptoms", "Rotate/monitor orchard sanitation practices"],
    },
    "Blueberry___healthy": {
        "crop": "Blueberry", "disease": "Healthy", "is_healthy": True, "severity": "Healthy",
        "symptoms": ["Deep green, glossy foliage", "No spotting or wilting", "Even, vigorous shoot growth"],
        "causes": ["Adequate soil acidity (pH 4.5-5.5)", "Consistent moisture without waterlogging", "Good sunlight exposure"],
        "treatment": ["No treatment needed", "Continue current care routine"],
        "prevention": ["Maintain acidic, well-drained soil", "Mulch to retain moisture", "Prune out dead or crossing canes annually"],
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "crop": "Cherry", "disease": "Powdery Mildew", "is_healthy": False, "severity": "Moderate",
        "symptoms": ["White, powdery fungal growth on leaves and shoots", "Curled or distorted young leaves", "Stunted shoot growth", "Reduced fruit quality and russeting"],
        "causes": ["Fungus Podosphaera clandestina", "Warm days with cool, humid nights", "Dense canopy limiting airflow", "High nitrogen fertilization promoting succulent growth"],
        "treatment": ["Apply sulfur or potassium bicarbonate fungicide at first sign", "Prune to open the canopy and increase light penetration", "Remove heavily infected shoots", "Repeat fungicide applications per label interval"],
        "prevention": ["Choose mildew-resistant cherry varieties where available", "Avoid excess nitrogen fertilization", "Prune annually for airflow", "Irrigate at the base rather than overhead"],
    },
    "Cherry_(including_sour)___healthy": {
        "crop": "Cherry", "disease": "Healthy", "is_healthy": True, "severity": "Healthy",
        "symptoms": ["Deep green leaves with no powdery residue", "Normal fruit development", "Vigorous shoot growth"],
        "causes": ["Good orchard sanitation", "Balanced nutrition", "Adequate airflow and sunlight"],
        "treatment": ["No treatment needed", "Continue current care routine"],
        "prevention": ["Prune annually for airflow", "Monitor regularly during warm humid spells", "Avoid overhead irrigation"],
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "crop": "Corn (Maize)", "disease": "Gray Leaf Spot", "is_healthy": False, "severity": "High",
        "symptoms": ["Small, tan rectangular lesions bound by leaf veins", "Lesions expand into gray-brown rectangular streaks", "Lower leaves affected first, progressing upward", "Premature leaf death reducing yield"],
        "causes": ["Fungus Cercospora zeae-maydis", "Warm, humid weather with heavy dew", "Continuous corn planting/reduced tillage", "Corn residue left on the soil surface"],
        "treatment": ["Apply a strobilurin or triazole foliar fungicide at early symptom onset", "Time fungicide applications around tasseling for high-risk fields", "Remove and destroy heavily infected residue after harvest", "Monitor fields weekly during warm, humid periods"],
        "prevention": ["Rotate with a non-host crop for at least one season", "Plant resistant hybrids", "Till under crop residue to reduce inoculum", "Avoid excessive plant density that limits airflow"],
    },
    "Corn_(maize)___Common_rust_": {
        "crop": "Corn (Maize)", "disease": "Common Rust", "is_healthy": False, "severity": "Moderate",
        "symptoms": ["Small, cinnamon-brown pustules on both leaf surfaces", "Pustules rupture releasing rusty spores", "Leaves may yellow and die in severe cases", "Elongated, oval-shaped lesions"],
        "causes": ["Fungus Puccinia sorghi", "Cool temperatures (60-77°F) with high humidity", "Windborne spore dispersal", "Susceptible hybrid varieties"],
        "treatment": ["Apply a foliar fungicide if rust appears before tasseling on susceptible hybrids", "Monitor severity; often minimal action needed on resistant hybrids", "Remove volunteer corn that can harbor spores"],
        "prevention": ["Plant rust-resistant hybrids", "Scout fields regularly during cool, humid periods", "Avoid late planting that extends susceptible growth stages into rust season"],
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "crop": "Corn (Maize)", "disease": "Northern Leaf Blight", "is_healthy": False, "severity": "High",
        "symptoms": ["Long, cigar-shaped gray-green lesions on leaves", "Lesions turn tan and may coalesce", "Lower leaves affected first", "Significant leaf area loss reducing photosynthesis"],
        "causes": ["Fungus Exserohilum turcicum", "Moderate temperatures with extended leaf wetness", "Continuous corn or minimal tillage", "Susceptible hybrids"],
        "treatment": ["Apply foliar fungicide at first lesion appearance, especially before tasseling", "Select resistant hybrids for future plantings", "Manage residue to lower inoculum load"],
        "prevention": ["Rotate crops to break the disease cycle", "Plant resistant hybrids", "Till residue after harvest to speed decomposition", "Scout fields regularly during humid weather"],
    },
    "Corn_(maize)___healthy": {
        "crop": "Corn (Maize)", "disease": "Healthy", "is_healthy": True, "severity": "Healthy",
        "symptoms": ["Uniform green leaf color", "No lesions or pustules", "Normal leaf and stalk growth"],
        "causes": ["Good soil fertility and moisture management", "Effective crop rotation", "Resistant hybrid selection"],
        "treatment": ["No treatment needed", "Continue current care routine"],
        "prevention": ["Rotate crops annually", "Scout fields periodically", "Maintain balanced nitrogen fertility"],
    },
    "Grape___Black_rot": {
        "crop": "Grape", "disease": "Black Rot", "is_healthy": False, "severity": "High",
        "symptoms": ["Small tan spots with dark borders on leaves", "Black, shriveled, mummified berries", "Reddish-brown lesions on shoots and tendrils", "Circular lesions with black fruiting bodies"],
        "causes": ["Fungus Guignardia bidwellii", "Warm, wet weather during spring and summer", "Overwintering in mummified berries and canes", "Poor canopy air circulation"],
        "treatment": ["Apply mancozeb or myclobutanil fungicide starting at bud break", "Remove mummified berries and infected canes during dormant pruning", "Improve canopy management to speed drying after rain", "Continue fungicide program through fruit set"],
        "prevention": ["Prune out and destroy mummified fruit each winter", "Choose resistant or tolerant grape varieties", "Maintain an open canopy for airflow", "Apply protective fungicide before wet periods"],
    },
    "Grape___Esca_(Black_Measles)": {
        "crop": "Grape", "disease": "Esca (Black Measles)", "is_healthy": False, "severity": "High",
        "symptoms": ["Tiger-stripe pattern of yellow/red-brown streaks between leaf veins", "Dark spots on berries with a measles-like appearance", "Sudden shoot or vine collapse ('apoplexy')", "Internal wood discoloration in cross-section"],
        "causes": ["Complex of fungi including Phaeomoniella chlamydospora", "Infection through pruning wounds", "Older, stressed vines are more susceptible", "Poor vascular health from long-term fungal colonization"],
        "treatment": ["Prune out and destroy visibly infected wood", "Protect pruning wounds with a wound sealant", "Remove severely declining vines to reduce inoculum", "There is no curative fungicide; management focuses on prevention"],
        "prevention": ["Prune during dry weather to reduce infection risk", "Use sanitized tools between vines", "Avoid large pruning wounds where possible", "Maintain vine vigor through balanced irrigation and nutrition"],
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "crop": "Grape", "disease": "Leaf Blight (Isariopsis Leaf Spot)", "is_healthy": False, "severity": "Moderate",
        "symptoms": ["Angular reddish-brown spots on leaves", "Spots merge into larger necrotic blotches", "Premature defoliation in severe cases", "Reduced vine vigor from leaf loss"],
        "causes": ["Fungus Pseudocercospora vitis (Isariopsis)", "Warm, humid conditions", "Dense canopy retaining moisture", "Infected leaf debris carrying over from prior season"],
        "treatment": ["Apply a labeled copper or mancozeb fungicide at early symptoms", "Remove and destroy heavily infected leaves", "Improve canopy airflow through leaf pulling", "Repeat fungicide applications through the humid season"],
        "prevention": ["Clear fallen leaf debris after harvest", "Maintain open canopy architecture", "Avoid overhead irrigation", "Monitor closely during warm, wet weather"],
    },
    "Grape___healthy": {
        "crop": "Grape", "disease": "Healthy", "is_healthy": True, "severity": "Healthy",
        "symptoms": ["Uniform green leaf color", "No spotting, streaking, or lesions", "Normal cluster and shoot development"],
        "causes": ["Good vineyard sanitation", "Balanced irrigation and nutrition", "Effective canopy management"],
        "treatment": ["No treatment needed", "Continue current care routine"],
        "prevention": ["Prune annually for airflow", "Scout regularly during the growing season", "Maintain sanitation of fallen debris"],
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "crop": "Orange", "disease": "Huanglongbing (Citrus Greening)", "is_healthy": False, "severity": "High",
        "symptoms": ["Asymmetric blotchy yellow mottling on leaves", "Small, lopsided, bitter-tasting fruit", "Green fruit that fails to ripen fully", "Twig dieback and thinning canopy"],
        "causes": ["Bacterium Candidatus Liberibacter spp.", "Spread by the Asian citrus psyllid insect vector", "Infected budwood or nursery stock", "No known cure once a tree is infected"],
        "treatment": ["Remove and destroy confirmed infected trees to limit spread", "Apply insecticide programs to control psyllid vectors", "Support tree vigor with balanced nutrition to prolong productivity", "Consult local agricultural extension for regulatory reporting requirements"],
        "prevention": ["Plant certified disease-free nursery stock", "Monitor and control Asian citrus psyllid populations", "Inspect trees regularly for mottled leaves and lopsided fruit", "Remove abandoned or neglected citrus trees nearby"],
    },
    "Peach___Bacterial_spot": {
        "crop": "Peach", "disease": "Bacterial Spot", "is_healthy": False, "severity": "Moderate",
        "symptoms": ["Small, angular, water-soaked leaf spots turning purple-brown", "Spots may fall out leaving a 'shot-hole' appearance", "Dark, sunken lesions on fruit", "Premature leaf drop reducing tree vigor"],
        "causes": ["Bacterium Xanthomonas arboricola pv. pruni", "Warm, wet, windy weather", "Spread by rain splash and contaminated tools", "Susceptible peach varieties"],
        "treatment": ["Apply copper-based bactericide during dormant and early season", "Prune out and destroy infected twigs during dormancy", "Avoid overhead irrigation to limit spread", "Minimize tree stress with proper fertilization and watering"],
        "prevention": ["Plant bacterial-spot-resistant peach varieties", "Avoid working in wet orchards to limit spread", "Maintain good air circulation through pruning", "Apply preventive copper sprays before wet spring weather"],
    },
    "Peach___healthy": {
        "crop": "Peach", "disease": "Healthy", "is_healthy": True, "severity": "Healthy",
        "symptoms": ["Uniform green leaf color", "No spotting or shot-hole marks", "Normal fruit development"],
        "causes": ["Good orchard sanitation", "Balanced fertilization and watering", "Effective disease prevention practices"],
        "treatment": ["No treatment needed", "Continue current care routine"],
        "prevention": ["Prune annually for airflow", "Avoid working trees when wet", "Scout regularly for early symptoms"],
    },
    "Pepper,_bell___Bacterial_spot": {
        "crop": "Bell Pepper", "disease": "Bacterial Spot", "is_healthy": False, "severity": "Moderate",
        "symptoms": ["Small, water-soaked spots on leaves turning brown", "Raised, scab-like spots on fruit", "Leaf yellowing and drop in severe cases", "Reduced marketable fruit yield"],
        "causes": ["Bacterium Xanthomonas campestris pv. vesicatoria", "Warm, humid, rainy conditions", "Contaminated seed or transplants", "Spread by splashing water and handling wet plants"],
        "treatment": ["Apply copper-based bactericide at first sign of symptoms", "Remove and destroy severely infected plants", "Avoid working in fields when foliage is wet", "Rotate to a non-host crop the following season"],
        "prevention": ["Use certified disease-free seed and transplants", "Practice crop rotation with non-solanaceous crops", "Avoid overhead irrigation", "Sanitize stakes, tools, and equipment between seasons"],
    },
    "Pepper,_bell___healthy": {
        "crop": "Bell Pepper", "disease": "Healthy", "is_healthy": True, "severity": "Healthy",
        "symptoms": ["Uniform green leaf color", "No spotting or lesions", "Normal fruit set and development"],
        "causes": ["Good field sanitation", "Balanced nutrition and irrigation", "Effective disease prevention practices"],
        "treatment": ["No treatment needed", "Continue current care routine"],
        "prevention": ["Rotate crops annually", "Use disease-free seed", "Scout regularly for early symptoms"],
    },
    "Potato___Early_blight": {
        "crop": "Potato", "disease": "Early Blight", "is_healthy": False, "severity": "Moderate",
        "symptoms": ["Dark brown spots with concentric 'target' rings on lower leaves", "Yellowing tissue surrounding lesions", "Premature defoliation starting from older leaves", "Dark, sunken lesions on tubers"],
        "causes": ["Fungus Alternaria solani", "Warm temperatures with alternating wet/dry periods", "Plant stress from low nitrogen or drought", "Infected crop debris in the soil"],
        "treatment": ["Apply chlorothalonil or azoxystrobin fungicide at first symptoms", "Remove and destroy heavily infected lower leaves", "Maintain adequate soil fertility to reduce plant stress", "Continue a regular fungicide rotation through the season"],
        "prevention": ["Rotate potatoes with non-host crops for 2-3 years", "Use certified disease-free seed potatoes", "Avoid overhead irrigation late in the day", "Maintain balanced fertilization, especially nitrogen"],
    },
    "Potato___Late_blight": {
        "crop": "Potato", "disease": "Late Blight", "is_healthy": False, "severity": "High",
        "symptoms": ["Water-soaked, pale-to-dark green lesions on leaves", "White fungal growth on leaf undersides in humid conditions", "Rapid blackening and collapse of foliage", "Reddish-brown rot on tubers"],
        "causes": ["Oomycete Phytophthora infestans", "Cool, wet, humid weather", "Rapid spread via windborne spores", "Infected seed tubers or volunteer plants"],
        "treatment": ["Apply a systemic fungicide (e.g., chlorothalonil or a phenylamide) immediately upon detection", "Destroy infected plants and tubers to prevent spread", "Harvest tubers only after foliage has fully died down", "Avoid irrigating late in the day to reduce leaf wetness"],
        "prevention": ["Plant certified late-blight-free seed potatoes", "Destroy volunteer potato plants and cull piles", "Choose resistant varieties where available", "Monitor local blight forecasts and apply preventive sprays before wet weather"],
    },
    "Potato___healthy": {
        "crop": "Potato", "disease": "Healthy", "is_healthy": True, "severity": "Healthy",
        "symptoms": ["Uniform green leaf color", "No lesions or wilting", "Normal foliage and tuber development"],
        "causes": ["Good field sanitation", "Balanced fertilization and irrigation", "Effective disease prevention practices"],
        "treatment": ["No treatment needed", "Continue current care routine"],
        "prevention": ["Rotate crops annually", "Use certified seed potatoes", "Scout fields regularly, especially in cool, wet weather"],
    },
    "Raspberry___healthy": {
        "crop": "Raspberry", "disease": "Healthy", "is_healthy": True, "severity": "Healthy",
        "symptoms": ["Deep green foliage", "No spotting or cane lesions", "Vigorous cane growth"],
        "causes": ["Good site drainage", "Balanced nutrition", "Effective pruning practices"],
        "treatment": ["No treatment needed", "Continue current care routine"],
        "prevention": ["Prune out old canes after fruiting", "Maintain good airflow between rows", "Scout regularly for early symptoms"],
    },
    "Soybean___healthy": {
        "crop": "Soybean", "disease": "Healthy", "is_healthy": True, "severity": "Healthy",
        "symptoms": ["Uniform green trifoliate leaves", "No spotting or discoloration", "Normal pod development"],
        "causes": ["Good soil fertility", "Effective crop rotation", "Adequate moisture management"],
        "treatment": ["No treatment needed", "Continue current care routine"],
        "prevention": ["Rotate crops annually", "Scout fields periodically", "Manage field drainage"],
    },
    "Squash___Powdery_mildew": {
        "crop": "Squash", "disease": "Powdery Mildew", "is_healthy": False, "severity": "Moderate",
        "symptoms": ["White, powdery fungal patches on leaf surfaces", "Leaves yellow and become brittle", "Reduced fruit size and quality", "Premature vine decline"],
        "causes": ["Fungi Podosphaera xanthii and Erysiphe cichoracearum", "Warm days with high humidity", "Dense plant canopy limiting airflow", "Moderate temperatures (68-80°F)"],
        "treatment": ["Apply sulfur, potassium bicarbonate, or a labeled fungicide at first sign", "Remove and destroy heavily infected leaves", "Improve airflow by spacing plants and thinning foliage", "Repeat fungicide applications per label interval"],
        "prevention": ["Choose powdery-mildew-resistant squash varieties", "Space plants adequately for airflow", "Water at the base rather than overhead", "Monitor closely during warm, humid weather"],
    },
    "Strawberry___Leaf_scorch": {
        "crop": "Strawberry", "disease": "Leaf Scorch", "is_healthy": False, "severity": "Moderate",
        "symptoms": ["Small purple spots that merge into larger scorched blotches", "Leaves appear dry and reddish-brown", "Reduced plant vigor and runner production", "Severe cases cause leaf curling"],
        "causes": ["Fungus Diplocarpon earlianum", "Warm, wet, humid conditions", "Dense, poorly ventilated plantings", "Infected leaf debris carrying over between seasons"],
        "treatment": ["Apply a labeled fungicide (captan or myclobutanil) at early symptoms", "Remove and destroy infected leaves after harvest", "Renovate beds to improve airflow", "Avoid overhead irrigation late in the day"],
        "prevention": ["Use disease-free transplants", "Space plants for good air circulation", "Remove old infected foliage after fruiting", "Rotate strawberry beds every few years"],
    },
    "Strawberry___healthy": {
        "crop": "Strawberry", "disease": "Healthy", "is_healthy": True, "severity": "Healthy",
        "symptoms": ["Uniform green leaf color", "No spotting or scorch marks", "Normal runner and fruit development"],
        "causes": ["Good bed sanitation", "Balanced fertilization and watering", "Effective disease prevention practices"],
        "treatment": ["No treatment needed", "Continue current care routine"],
        "prevention": ["Renovate beds annually", "Use disease-free transplants", "Scout regularly for early symptoms"],
    },
    "Tomato___Bacterial_spot": {
        "crop": "Tomato", "disease": "Bacterial Spot", "is_healthy": False, "severity": "Moderate",
        "symptoms": ["Small, water-soaked spots on leaves that turn dark brown", "Raised, scabby spots on green fruit", "Leaf yellowing and drop in severe infections", "Spots may have a greasy appearance"],
        "causes": ["Bacterium Xanthomonas spp.", "Warm, wet, humid conditions", "Contaminated seed or transplants", "Spread by splashing water and handling wet foliage"],
        "treatment": ["Apply copper-based bactericide at first symptoms", "Remove and destroy severely infected plants", "Avoid handling plants when wet", "Rotate to non-host crops the following season"],
        "prevention": ["Use certified disease-free seed and transplants", "Practice crop rotation", "Avoid overhead irrigation", "Stake plants for airflow and disinfect tools regularly"],
    },
    "Tomato___Early_blight": {
        "crop": "Tomato", "disease": "Early Blight", "is_healthy": False, "severity": "Moderate",
        "symptoms": ["Dark brown spots with concentric target-like rings on older leaves", "Yellowing around lesions", "Stem lesions near the soil line", "Progressive lower-leaf defoliation"],
        "causes": ["Fungus Alternaria solani", "Warm temperatures with periods of leaf wetness", "Plant stress or poor nutrition", "Infected debris left in soil"],
        "treatment": ["Apply chlorothalonil or azoxystrobin fungicide at first symptoms", "Remove and destroy infected lower leaves", "Mulch to reduce soil splash onto foliage", "Maintain consistent watering and fertility"],
        "prevention": ["Rotate crops with non-solanaceous plants", "Stake or cage plants to improve airflow", "Water at the base of plants", "Remove volunteer tomato and potato plants"],
    },
    "Tomato___Late_blight": {
        "crop": "Tomato", "disease": "Late Blight", "is_healthy": False, "severity": "High",
        "symptoms": ["Large, water-soaked, greasy-looking lesions on leaves", "White fungal growth on leaf undersides in humid weather", "Rapid blackening of stems and foliage", "Firm, brown, greasy lesions on fruit"],
        "causes": ["Oomycete Phytophthora infestans", "Cool, wet, humid weather", "Rapid windborne spore spread", "Infected transplants or nearby potato crops"],
        "treatment": ["Apply a systemic fungicide immediately upon first detection", "Remove and destroy infected plants promptly", "Avoid working in fields when foliage is wet", "Improve airflow through staking and pruning"],
        "prevention": ["Plant resistant tomato varieties where available", "Avoid overhead irrigation", "Monitor regional blight forecasts", "Destroy volunteer tomato and potato plants promptly"],
    },
    "Tomato___Leaf_Mold": {
        "crop": "Tomato", "disease": "Leaf Mold", "is_healthy": False, "severity": "Moderate",
        "symptoms": ["Pale green to yellow spots on upper leaf surface", "Olive-green to grayish-purple fuzzy mold on undersides", "Leaves curl and wither in severe cases", "Reduced fruit yield from defoliation"],
        "causes": ["Fungus Passalora fulva (Fulvia fulva)", "High humidity (above 85%) especially in greenhouses", "Poor ventilation and air circulation", "Warm temperatures (70-80°F)"],
        "treatment": ["Improve ventilation and reduce humidity around plants", "Apply a labeled fungicide (chlorothalonil or copper) at first symptoms", "Remove and destroy infected leaves", "Space plants to reduce canopy density"],
        "prevention": ["Grow resistant tomato varieties, especially in greenhouses", "Ventilate greenhouses and high tunnels well", "Avoid overhead watering", "Space and prune plants for airflow"],
    },
    "Tomato___Septoria_leaf_spot": {
        "crop": "Tomato", "disease": "Septoria Leaf Spot", "is_healthy": False, "severity": "Moderate",
        "symptoms": ["Small, circular spots with dark borders and gray centers", "Tiny black fruiting bodies visible in spot centers", "Lower leaves affected first, progressing upward", "Significant defoliation in severe cases"],
        "causes": ["Fungus Septoria lycopersici", "Warm, wet, humid conditions", "Splashing water spreading spores from soil", "Infected crop debris left in the field"],
        "treatment": ["Apply chlorothalonil or copper-based fungicide at first symptoms", "Remove and destroy infected lower leaves", "Mulch around plants to reduce soil splash", "Continue fungicide applications through wet weather"],
        "prevention": ["Rotate crops away from tomato/potato for 1-2 years", "Stake and mulch plants to reduce splash", "Water at the base rather than overhead", "Remove and destroy crop debris after harvest"],
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "crop": "Tomato", "disease": "Two-Spotted Spider Mite Damage", "is_healthy": False, "severity": "Moderate",
        "symptoms": ["Fine yellow stippling or speckling on leaves", "Fine webbing on leaf undersides and between stems", "Leaves turn bronze and dry out in heavy infestations", "Reduced plant vigor and fruit set"],
        "causes": ["Infestation by Tetranychus urticae (two-spotted spider mite)", "Hot, dry weather favoring mite reproduction", "Dusty conditions along field edges", "Overuse of broad-spectrum insecticides killing natural predators"],
        "treatment": ["Apply a labeled miticide or insecticidal soap, thoroughly covering leaf undersides", "Introduce or conserve predatory mites where feasible", "Rinse foliage with a strong water spray to dislodge mites", "Repeat treatment per label as mite eggs continue hatching"],
        "prevention": ["Keep plants adequately irrigated during hot, dry spells", "Avoid unnecessary broad-spectrum insecticide use", "Monitor leaf undersides regularly during hot weather", "Reduce dust near plantings"],
    },
    "Tomato___Target_Spot": {
        "crop": "Tomato", "disease": "Target Spot", "is_healthy": False, "severity": "Moderate",
        "symptoms": ["Brown lesions with concentric target-like rings on leaves", "Lesions on stems and fruit with similar ringed pattern", "Leaf yellowing and premature drop", "Coalescing lesions in severe infections"],
        "causes": ["Fungus Corynespora cassiicola", "Warm, humid, wet conditions", "Extended leaf wetness periods", "Infected plant debris in the field"],
        "treatment": ["Apply a labeled fungicide (chlorothalonil or azoxystrobin) at first symptoms", "Remove and destroy heavily infected leaves and fruit", "Improve airflow through staking and pruning", "Continue fungicide rotation through humid periods"],
        "prevention": ["Rotate crops with non-host species", "Stake and prune for good air circulation", "Avoid overhead irrigation", "Remove crop debris after harvest"],
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "crop": "Tomato", "disease": "Tomato Yellow Leaf Curl Virus", "is_healthy": False, "severity": "High",
        "symptoms": ["Upward curling and cupping of leaves", "Yellowing along leaf margins and between veins", "Severe stunting of plant growth", "Significant reduction in flowering and fruit set"],
        "causes": ["Begomovirus transmitted by the silverleaf/sweetpotato whitefly", "Infected transplants introducing the virus to a field", "High whitefly populations, especially in warm climates", "No cure once a plant is infected"],
        "treatment": ["Remove and destroy infected plants promptly to reduce virus reservoirs", "Apply an insecticide program targeting whitefly vectors", "Use reflective mulches to deter whiteflies", "Avoid planting new tomatoes near heavily infected fields"],
        "prevention": ["Plant virus-resistant tomato varieties", "Use whitefly-proof screening in seedling production", "Control whitefly populations early in the season", "Remove weeds that can host whiteflies and the virus"],
    },
    "Tomato___Tomato_mosaic_virus": {
        "crop": "Tomato", "disease": "Tomato Mosaic Virus", "is_healthy": False, "severity": "Moderate",
        "symptoms": ["Mottled light and dark green mosaic pattern on leaves", "Leaf distortion, curling, or fern-like narrowing", "Stunted plant growth", "Uneven fruit ripening with internal browning"],
        "causes": ["Tobamovirus (ToMV), highly stable and mechanically transmissible", "Contaminated tools, hands, or tobacco products", "Infected seed", "Spread through plant-to-plant contact during handling"],
        "treatment": ["Remove and destroy infected plants to reduce spread", "Disinfect tools and hands with a dilute bleach or milk solution between plants", "Avoid handling healthy plants after touching infected ones", "There is no chemical cure once plants are infected"],
        "prevention": ["Use certified virus-free seed and transplants", "Wash hands and disinfect tools between handling plants", "Avoid using tobacco products near tomato plants", "Choose resistant varieties where available"],
    },
    "Tomato___healthy": {
        "crop": "Tomato", "disease": "Healthy", "is_healthy": True, "severity": "Healthy",
        "symptoms": ["Uniform green leaf color", "No spotting, curling, or mosaic patterns", "Normal flowering and fruit development"],
        "causes": ["Good field or greenhouse sanitation", "Balanced fertilization and irrigation", "Effective pest and disease management"],
        "treatment": ["No treatment needed", "Continue current care routine"],
        "prevention": ["Rotate crops annually", "Use disease-free seed and transplants", "Scout regularly for early symptoms of pests and disease"],
    },
}


def get_disease_info(class_name: str) -> DiseaseInfo:
    """Return disease info for a class name, falling back to a safe default."""
    if class_name in DISEASE_DB:
        return DISEASE_DB[class_name]
    # Fallback for any unexpected/unmapped label
    parts = class_name.split("___")
    crop = parts[0].replace("_", " ") if parts else "Unknown"
    disease = parts[1].replace("_", " ") if len(parts) > 1 else "Unknown"
    return {
        "crop": crop,
        "disease": disease,
        "is_healthy": "healthy" in class_name.lower(),
        "severity": "Unknown",
        "symptoms": ["No information available for this class."],
        "causes": ["No information available for this class."],
        "treatment": ["Consult a local agronomist or extension office."],
        "prevention": ["Maintain good general crop hygiene and monitoring."],
    }
