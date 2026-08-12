# rag.py — RAG setup: document loading, embeddings, FAISS retriever

import os
import httpx
from pathlib import Path
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import API_KEY, BASE_URL


def build_rag_retriever(docs_path: str = "travel_docs"):
    """Build a FAISS vector store from travel documents.

    The knowledge base files are (re)written on every call so edits to
    _write_knowledge_base take effect immediately, without requiring a manual
    delete of travel_docs/. Any extra .txt files a user drops into travel_docs/
    are picked up too, since loading still globs the whole directory.
    """
    os.makedirs(docs_path, exist_ok=True)
    _write_knowledge_base(docs_path)

    documents = []
    for txt_file in Path(docs_path).glob("**/*.txt"):
        documents.extend(TextLoader(str(txt_file)).load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings(
        base_url=BASE_URL,
        api_key=API_KEY,
        model="azure/genailab-maas-text-embedding-3-large",
        http_client=httpx.Client(verify=False),
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 6})


def _write_knowledge_base(path: str):
    """Writes one knowledge-base file per dataset region (matching recommender.py's
    REGION_CODES), each covering hotels, transport, visas/safety, highlights, and
    budget in one place — so a single retrieved chunk carries complete context for
    that region instead of fragments scattered across topic-only files.
    """
    docs = {
        "region_europe.txt": """
EUROPE — Travel Knowledge Base

HOTELS & ACCOMMODATION
City-center hotels in Western Europe (Paris, Rome, Barcelona, Amsterdam) charge
a tourist tax of $1-5 per person per night, added at checkout, not in the quoted
rate. Many buildings in old town centers lack elevators; request a lower floor
if stairs are a concern. Budget/hostel tier runs $25-60/night for a dorm bed or
basic private room. Mid-range hotels run $90-180/night with private bath and
breakfast often included. Upscale hotels run $200-380/night with concierge and
central locations. Luxury runs $400+/night. Eastern Europe (Poland, Hungary,
Romania, Balkans) is typically 30-40 percent cheaper than Western Europe for
comparable quality. Book 6-8 weeks ahead for the best combined rates in peak
summer (June-August) and around Christmas markets (late November-December).

GETTING AROUND
Eurail/Interrail passes ($200-500) offer real savings for multi-country trips
of 5+ days; point-to-point tickets booked in advance are cheaper for a single
route. Budget carriers (Ryanair, EasyJet, Wizz Air) connect most cities for
$30-80 one-way but charge extra for checked bags and seat selection. City
metros (Paris Metro, London Underground, Barcelona Metro, Berlin U-Bahn) run
$1.50-3 per ride; multi-day travel passes pay for themselves after 3-4 rides.
Renting a car is worth it for rural regions (Tuscany, the Scottish Highlands,
the Balkans) but a burden in old-town centers with restricted traffic zones.

VISAS, SAFETY & ADVISORIES
The Schengen Area lets many nationalities enter visa-free for up to 90 days
within any 180-day period; this 90/180 rule applies across the whole zone, not
per country — track total days carefully if visiting multiple Schengen states.
The UK, Ireland, and parts of the Balkans are outside Schengen and have their
own entry rules. Pickpocketing is the most common issue in tourist-dense spots
(train stations, landmarks, crowded trams); use a cross-body bag with a zip
close to your body. Standard EU emergency number is 112 everywhere in the bloc.

HIGHLIGHTS
Paris (Louvre, Eiffel Tower, Montmartre), Rome (Colosseum, Vatican Museums,
Trastevere), Barcelona (Sagrada Familia, Park Guell, Gothic Quarter), Amsterdam
(canal ring, Rijksmuseum, Jordaan), Prague (Old Town Square, Charles Bridge),
Santorini and the Greek islands, the Amalfi Coast, and the fjords of Norway.
Book skip-the-line tickets for major landmarks weeks in advance in summer.

BUDGET & DAILY COSTS
Mid-range daily budget: $100-180/day in major Western European cities
(accommodation, meals, local transport, one paid attraction); Eastern Europe
runs $60-110/day for comparable comfort. Shoulder seasons (April-May,
September-October) cut both crowds and prices meaningfully versus peak summer.

TIPPING
Not obligatory; rounding up the bill or adding 5-10 percent is typical, and a
service charge is often already included on the check — check before adding
extra.
""",

        "region_north_america.txt": """
NORTH AMERICA (USA, Canada, Mexico & Central America) — Travel Knowledge Base

HOTELS & ACCOMMODATION
In the United States, resort and destination fees ($20-45/night) are common
in cities like Las Vegas, Miami, and Honolulu and are often NOT included in
the quoted room rate — always check the total at checkout, not just the
booking price. Budget motels run $60-100/night; mid-range hotels $120-220;
upscale $250-450; luxury $500+. Canada's major cities (Toronto, Vancouver,
Montreal) run similar to US mid-size cities, with an added ~13-15 percent tax
depending on province. Mexico and Central America (Costa Rica, Panama,
Guatemala) offer strong value: boutique hotels for $40-90/night and all-
inclusive beach resorts from $120/night per person.

GETTING AROUND
Domestic flights in the US and Canada are often cheaper than long-distance
trains; book 3-6 weeks out for the best fares. Amtrak and VIA Rail are scenic
but slower and pricier than flying on long routes. Rental cars are the most
practical option outside major city centers; budget $40-80/day plus insurance
and fuel, and note that an International Driving Permit is required for
non-US/Canadian visitors renting in Mexico and Central America. Rideshare
(Uber/Lyft/DiDi) is widely available in cities; in Central America, shared
shuttle vans are the standard budget option between towns.

VISAS, SAFETY & ADVISORIES
ESTA authorization (or a visa) is required in advance for Visa Waiver Program
travelers entering the US; apply at least 72 hours before departure. Canada
has an equivalent eTA for visa-exempt travelers arriving by air. Mexico and
most Central American countries allow visa-free entry for many nationalities
for 90-180 days — verify per country. Travel insurance covering medical
evacuation is strongly recommended given high US healthcare costs. In Mexico
and parts of Central America, stick to well-traveled tourist routes and avoid
unlicensed taxis at night; check current regional advisories before rural or
border-area travel.

HIGHLIGHTS
New York (Central Park, Broadway, Museum Mile), San Francisco (Golden Gate
Bridge, Alcatraz), Los Angeles (Hollywood, Getty Center, Santa Monica),
the Grand Canyon and national parks road-trip circuit, Banff and the Canadian
Rockies, Mexico City (Teotihuacan, Frida Kahlo Museum), the Yucatan and Tulum
ruins, and Costa Rica's cloud forests and volcanoes.

BUDGET & DAILY COSTS
US/Canada major cities: $150-250/day mid-range (smaller cities and towns
notably cheaper). Mexico and Central America: $50-100/day covers comfortable
mid-range travel; backpacker budgets can run $25-40/day.

TIPPING
15-20 percent is standard at US and Canadian restaurants and is generally
expected, not optional; many receipts now suggest 18-25 percent by default.
In Mexico and Central America, 10 percent is typical at sit-down restaurants.
""",

        "region_caribbean.txt": """
CARIBBEAN — Travel Knowledge Base

HOTELS & ACCOMMODATION
All-inclusive resorts dominate the market in Jamaica, the Dominican Republic,
Bahamas, and Antigua, typically $150-350/night per person covering meals and
drinks — often better value than paying a la carte once flights and food are
factored in. Boutique guesthouses on smaller islands (St. Lucia, Dominica,
Grenada) run $70-150/night. A resort fee or "green fee" ($10-30/night) is
common on top of the room rate on many islands — confirm before booking.

GETTING AROUND
Inter-island travel is mostly by small regional airlines (LIAT, Cayman
Airways, InterCaribbean) or ferries, which can be pricier and less frequent
than mainland routes — book with buffer time given schedule changes. On-island
transport is typically taxi or rental car; driving is on the left in several
former British territories (Jamaica, Barbados, Trinidad and Tobago) — check
before renting. Cruise stopovers mean many visitors only see a single port
town; venturing beyond the cruise-terminal zone usually means a licensed
taxi tour.

VISAS, SAFETY & ADVISORIES
Most Caribbean nations allow visa-free entry for major passport holders for
30-90 days; some islands charge a departure/tourist tax payable at the
airport (often now bundled into the airfare). Hurricane season runs roughly
June-November, peaking August-October — check storm forecasts and trip
insurance coverage if traveling in this window. Petty theft can occur in
resort areas outside the guarded perimeter; keep valuables in the room safe.

HIGHLIGHTS
Turquoise-water beaches across the Bahamas and Turks and Caicos, Blue
Mountains coffee tours and reggae history in Jamaica, the rainforest and
Pitons of St. Lucia, Carnival season in Trinidad, snorkeling and diving in
Bonaire and the Cayman Islands, and colonial old towns in Havana and Santo
Domingo.

BUDGET & DAILY COSTS
All-inclusive resort stays: $150-350/day per person all-in. Independent
island-hopping (guesthouses, local food, ferries): $70-130/day. The Caribbean
skews pricier than mainland Central America for comparable comfort due to
import costs on most islands.

TIPPING
10-15 percent is customary at restaurants; many all-inclusive resorts already
fold gratuities into the package — check your booking terms before tipping
again at the resort.
""",

        "region_asia.txt": """
ASIA (East, South, Southeast & Central Asia) — Travel Knowledge Base

HOTELS & ACCOMMODATION
Japan: business hotels ($60-120/night) offer compact but efficient rooms near
train stations; traditional ryokan stays ($150-400/night) include kaiseki
dinner and onsen access — book 2-3 months ahead in peak season (cherry
blossom, autumn foliage). Southeast Asia (Thailand, Vietnam, Bali, Philippines)
offers excellent value: $30-70/night often gets a pool and breakfast included;
book resorts directly for free upgrades. South Asia (India, Sri Lanka, Nepal)
ranges from $15-40/night budget guesthouses to $100+ heritage hotels. South
Korea and Singapore run closer to Japan pricing in city centers. Central Asia
(Kazakhstan, Uzbekistan, Kyrgyzstan) has a smaller hotel market with $30-80
mid-range options concentrated in capital cities along the old Silk Road route.

GETTING AROUND
Japan's JR Pass ($280-450 for 7-14 days) covers most Shinkansen bullet trains
and is only sold to short-term visitors — buy before arrival. Tokyo/Osaka
subways run on rechargeable Suica/Pasmo IC cards that also work at
convenience stores. Southeast Asia: regional budget airlines (AirAsia,
VietJet, Scoot) offer one-way fares from $20-60; overnight trains and buses
are common and cheap for cross-country travel; tuk-tuks and Grab (local
rideshare) are the easiest way around cities — always confirm the fare or use
the app estimate. India: domestic flights and the extensive rail network
(book via IRCTC well ahead for popular routes) are the standard long-distance
options; auto-rickshaws and ride-hailing apps cover local trips.

VISAS, SAFETY & ADVISORIES
Japan offers visa-free entry for many nationalities for stays up to 90 days.
Southeast Asia: visa-on-arrival or e-visa is common for 15-30 day stays, but
rules differ significantly by country — check individually. India requires an
e-visa in advance for most nationalities; apply at least a few weeks ahead.
Tap water is generally not safe to drink across Southeast Asia and South Asia
— use bottled or filtered water. Dengue fever precautions (repellent, avoiding
standing water) are advised in rainy season across the region. Japan and
Singapore have very low crime rates; standard city precautions apply elsewhere.

HIGHLIGHTS
Tokyo (Shibuya, Senso-ji Temple, teamLab), Kyoto (Fushimi Inari Shrine,
Arashiyama Bamboo Grove), Bangkok (Grand Palace, floating markets), Bali
(Uluwatu Temple, Ubud rice terraces), Hanoi and Ha Long Bay, Singapore's
Gardens by the Bay, the Taj Mahal and Rajasthan's forts, and the Himalayan
trekking routes of Nepal.

BUDGET & DAILY COSTS
Japan: $120-200/day mid-range including hotel, meals, local transport, and one
paid attraction — Tokyo and Kyoto run at the higher end. Southeast Asia:
$40-80/day covers comfortable mid-range travel; backpacker budgets can go as
low as $25-35/day. South Asia: often the best value globally at $25-60/day
mid-range. Singapore and South Korea run closer to $100-160/day.

TIPPING
Tipping is not expected and can even be considered impolite in Japan and much
of East Asia. In Southeast Asia and South Asia, rounding up or leaving small
change is appreciated but not required at most local eateries.
""",

        "region_middle_east.txt": """
MIDDLE EAST — Travel Knowledge Base

HOTELS & ACCOMMODATION
Dubai and Abu Dhabi run a wide range from $80/night budget business hotels to
$500+/night at landmark luxury properties; rates spike sharply during major
events and holidays. Istanbul offers strong value: boutique hotels in Sultanahmet
from $50-120/night with breakfast typically included. Israel and Jordan run
mid-range hotels around $90-180/night; desert camps near Wadi Rum and the
Dead Sea offer a distinctive $60-150/night experience. Saudi Arabia's tourism
infrastructure is newer and concentrated in Riyadh, Jeddah, and AlUla, with
$100-250/night mid-to-upscale hotel options.

GETTING AROUND
Dubai and Abu Dhabi have modern metro systems and are very rideshare-friendly
(Careem, Uber). Istanbul's tram, metro, and ferry network is inexpensive and
efficient — get an Istanbulkart for all public transit. Long-distance travel
between Jordan, Israel, and the Gulf states is primarily by air; overland
border crossings exist but can involve lengthy security processing, so build
in buffer time. Renting a car is the practical way to explore Wadi Rum, Petra,
and desert regions where public transit is sparse.

VISAS, SAFETY & ADVISORIES
UAE, Qatar, and Israel offer visa-free or visa-on-arrival entry for many
Western passport holders; Saudi Arabia now issues e-visas for tourism to many
nationalities. Modest dress is expected at religious sites throughout the
region regardless of gender, and in more conservative areas generally.
Alcohol availability varies sharply by country (widely available in UAE hotels
and licensed venues, restricted or unavailable in Saudi Arabia). Check current
regional travel advisories before finalizing an itinerary, as political
conditions can shift by country and border area — this region has more
country-to-country variance in safety guidance than most.

HIGHLIGHTS
Petra and Wadi Rum in Jordan, the Old City of Jerusalem and the Dead Sea,
the Burj Khalifa and desert safaris in Dubai, Istanbul's Hagia Sophia and
Grand Bazaar, Cappadocia's hot-air balloons, and the ancient sites of AlUla
in Saudi Arabia.

BUDGET & DAILY COSTS
UAE and Qatar: $120-220/day mid-range, higher in peak season. Israel: similar
range, among the pricier destinations in the region. Jordan and Turkey offer
better value at $60-110/day mid-range. Saudi Arabia's newer tourist sites run
$100-180/day mid-range including guided access where required.

TIPPING
10 percent is common at restaurants across the region; many bills already
include a service charge — check before adding extra. In the Gulf states,
rounding up for taxis and casual service is typical.
""",

        "region_south_america.txt": """
SOUTH AMERICA — Travel Knowledge Base

HOTELS & ACCOMMODATION
Boutique hotels in major capitals (Buenos Aires, Santiago, Lima, Bogota) run
$50-120/night mid-range; luxury properties in tourist hubs like Cusco and
Cartagena run $150-350/night. Amazon lodges (Peru, Ecuador, Brazil) are
typically sold as multi-day all-inclusive packages ($150-400/night) covering
meals and guided excursions rather than a simple room rate. Hostels in
backpacker circuits (Peru, Bolivia, Colombia) run $10-25/night for a dorm bed.

GETTING AROUND
Long-distance buses are the backbone of overland travel and are notably
comfortable on major routes (Argentina and Chile in particular offer
"cama"/reclining-seat long-haul buses); domestic flights are worth the extra
cost for very long distances (e.g., Buenos Aires to Iguazu, Lima to Cusco).
Altitude matters for trip planning in the Andes (Cusco, La Paz, Quito sit
above 3,000m) — build in a low-activity acclimatization day on arrival.
Uber/local rideshare apps operate in most major cities; agree fares upfront
with any unmetered taxi.

VISAS, SAFETY & ADVISORIES
Most South American countries allow visa-free entry for 90 days for many
Western passport holders; Brazil has reintroduced visa requirements for some
nationalities in recent years — verify current rules before booking flights.
Yellow fever vaccination is recommended or required for Amazon-region travel
in several countries — check requirements 4-6 weeks ahead at a travel clinic.
Petty theft (bag-snatching, distraction theft) is the most common issue in
city centers and bus terminals; avoid displaying phones/cameras openly on
public transit in larger cities.

HIGHLIGHTS
Machu Picchu and the Sacred Valley in Peru, the Amazon rainforest across
Peru/Ecuador/Brazil, Patagonia's glaciers and trekking in Argentina and Chile,
Rio de Janeiro's Christ the Redeemer and Copacabana, the Galapagos Islands,
the Salar de Uyuni salt flats in Bolivia, and Cartagena's colonial old town.

BUDGET & DAILY COSTS
$50-100/day covers comfortable mid-range travel across most of the continent;
Argentina and Chile run slightly higher ($70-130/day), while Bolivia,
Colombia, and Peru's non-touristy areas can go as low as $30-50/day
backpacker style. Amazon lodge packages are a separate, higher line-item
budget best planned for as their own multi-day expense.

TIPPING
10 percent is typical and appreciated in restaurants across most of the
continent, though not always strictly expected outside tourist-oriented
establishments; check if a service charge is already added.
""",

        "region_africa.txt": """
AFRICA — Travel Knowledge Base

HOTELS & ACCOMMODATION
Safari lodges and tented camps (Kenya, Tanzania, Botswana, South Africa) are
typically sold as all-inclusive multi-night packages ($200-600+/night per
person) covering meals, drinks, and game drives — treat this as its own
budget category rather than a nightly room rate. City hotels in Cape Town,
Nairobi, Marrakech, and Cairo run $50-150/night mid-range. Riads in Morocco's
medinas ($40-100/night) offer a distinctive boutique alternative to standard
hotels. Island destinations (Seychelles, Mauritius, Cape Verde) skew upscale,
with mid-range resorts from $150-300/night.

GETTING AROUND
Domestic flights are the practical way to cover long distances between safari
regions and cities (e.g., Nairobi to the Maasai Mara, Cape Town to Kruger) —
book through the lodge/tour operator where possible for coordinated transfers.
Self-driving is common and enjoyable in South Africa and Namibia on well-
maintained roads; a 4x4 is recommended for Namibia's more remote routes. In
North Africa (Morocco, Tunisia, Egypt), trains and shared "grand taxis"
connect major cities affordably; guided tours are the norm for the Sahara and
archaeological sites. An International Driving Permit is required for renting
in most African countries.

VISAS, SAFETY & ADVISORIES
Requirements vary widely: Kenya and Tanzania use e-visas; South Africa allows
visa-free entry for many nationalities for 90 days; Egypt offers visa-on-
arrival for many passport holders. Yellow fever vaccination is required for
entry to several countries if arriving from another endemic country, and
recommended more broadly — confirm with a travel clinic 4-6 weeks ahead.
Malaria prophylaxis is advised for safari regions outside major cities; discuss
options with a travel doctor. Safari operators handle most on-ground safety
logistics, but independent city travel in North Africa benefits from typical
precautions around markets and tourist zones.

HIGHLIGHTS
Safari game drives in the Maasai Mara and Serengeti, Victoria Falls on the
Zambia-Zimbabwe border, Cape Town's Table Mountain and the Cape Winelands,
the pyramids of Giza, the medinas and Atlas Mountains of Morocco, gorilla
trekking in Uganda and Rwanda, and the beaches of Zanzibar and the Seychelles.

BUDGET & DAILY COSTS
Safari packages: $200-600+/day per person all-inclusive — plan this as a
dedicated line item. City and independent travel (Cape Town, Marrakech,
Cairo): $50-100/day mid-range. North African budget travel can run as low as
$30-50/day outside peak season.

TIPPING
Tipping safari guides and drivers ($10-20/day per guide is a common guideline)
is customary and often forms a meaningful part of their income; ask your
operator for local norms. City restaurants: 10 percent is typical where not
already included.
""",

        "region_oceania.txt": """
OCEANIA (Australia, New Zealand & Pacific Islands) — Travel Knowledge Base

HOTELS & ACCOMMODATION
Australia and New Zealand price similarly to North America/Western Europe:
budget hostels $30-60/night, mid-range hotels $120-220/night, upscale
$250-450/night. Fiji, Vanuatu, and Samoa center their tourism on overwater
bungalows and beach resorts, often sold as package deals from $200-500/night
including some meals. Smaller Pacific nations (Palau, Micronesia, Marshall
Islands, Nauru, Solomon Islands) have a much smaller hotel market — book
well ahead since availability is limited, especially around dive season.

GETTING AROUND
Domestic flights are essential for Australia's vast distances (Sydney to
Perth is a 5-hour flight) — book budget carriers (Jetstar, Virgin Australia)
weeks ahead. New Zealand is well suited to road trips; campervan rental is a
popular way to see both islands at your own pace. Inter-island travel in the
Pacific is mostly by small regional airlines with limited weekly frequency —
build flexible buffer days into multi-island itineraries. Ferries connect
some island groups (e.g., within Fiji) at a lower cost than flying.

VISAS, SAFETY & ADVISORIES
Australia requires an eVisitor or ETA for most visa-exempt nationalities,
arranged online before departure. New Zealand requires an NZeTA for visa-
waiver travelers. Most Pacific Island nations allow visa-free entry for
30-90 days for major passport holders. Sun exposure is a genuine risk across
the region — the ozone layer is thinner over Australia/NZ and reef glare adds
to UV exposure; high-SPF sunscreen and shade breaks are worth planning for.
Cyclone season in the South Pacific runs roughly November-April — check
forecasts if traveling to Fiji, Vanuatu, or Samoa in this window.

HIGHLIGHTS
The Great Barrier Reef and Sydney Opera House in Australia, Milford Sound and
Hobbiton in New Zealand, Fiji's Mamanuca and Yasawa Islands, Bora Bora-style
overwater bungalow resorts across the Pacific, WWII history sites in Palau and
the Solomon Islands, and world-class diving throughout Micronesia.

BUDGET & DAILY COSTS
Australia and New Zealand: $130-220/day mid-range, comparable to Western
Europe/North America. Fiji and larger resort islands: $150-300/day for
package-style resort stays. Smaller Pacific nations can run leaner for
independent travelers ($60-100/day) but flights between islands are a
significant added cost worth budgeting separately.

TIPPING
Not customary in Australia or New Zealand — service is included in listed
prices, and tipping is appreciated but optional. Pacific Island resorts
often include gratuities in the package rate; check your booking before
tipping again on-site.
""",
    }
    for filename, content in docs.items():
        with open(os.path.join(path, filename), "w") as f:
            f.write(content)
