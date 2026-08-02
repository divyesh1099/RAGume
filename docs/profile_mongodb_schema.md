# Profile Parser MongoDB Schema

This is the target profile document shape for the parser and agentic form filler. The current app still persists through SQLAlchemy, but `profile_data.auto` / `profile_data.canonical` now normalize toward this MongoDB-ready shape.

## `profiles`

One document per candidate profile.

```js
{
  _id: ObjectId,
  user_id: ObjectId | string,
  profile_name: string,
  status: "draft" | "review" | "canonical",

  identity: {
    full_name: string | null,
    name: {
      prefix: string | null,
      first_name: string | null,
      middle_name: string | null,
      last_name: string | null,
      preferred_name: string | null
    },
    headline: string | null,
    summary: string | null,
    current_position: string | null,
    target_headline: string | null,
    date_of_birth: string | null,
    location: string | null,
    emails: [string],
    email_addresses: [{ label: string, email: string }],
    phones: [string]
  },

  public_profiles: [{
    site_name: string | null,
    label: string,
    title: string | null,
    username: string | null,
    profile_type: string | null,
    url: string
  }],

  addresses: [{
    label: string | null,
    country: string | null,
    state_province: string | null,
    city: string | null,
    zip_code: string | null,
    local_area: string | null,
    street_address: string | null,
    room_flat_floor: string | null,
    building_number: string | null,
    nearby_landmark: string | null,
    residence_start_date: string | null,
    residence_end_date: string | null,
    source_document_ids: [string]
  }],

  skills: [string],
  skill_details: [{
    name: string,
    details: string | null,
    proficiency_out_of_10: number | null,
    category: string | null,
    source_document_ids: [string]
  }],

  work_experience: [{
    company_name: string | null,
    organization: string | null,
    title: string | null,
    roles: [string],
    location: string | null,
    start_date: string | null,
    end_date: string | null,
    is_current: boolean | null,
    expected_end_date: string | null,
    notice_period: string | null,
    summary: string | null,
    description: string | null,
    highlights: [string],
    awards_achievements: [ProfileRecord],
    certificates: [ProfileRecord],
    certifications: [ProfileRecord],
    source_document_ids: [string]
  }],

  education: [{
    institute_name: string | null,
    university_name: string | null,
    institution: string | null,
    degree: string | null,
    degree_type: string | null,
    diploma: string | null,
    field_of_study: string | null,
    specialization: string | null,
    attendance_mode: "online" | "physical" | "hybrid" | null,
    location: string | null,
    start_date: string | null,
    end_date: string | null,
    summary: string | null,
    awards_achievements: [ProfileRecord],
    certificates: [ProfileRecord],
    certifications: [ProfileRecord],
    source_document_ids: [string]
  }],

  projects: [{
    name: string | null,
    project_owners: [string],
    project_site: string | null,
    organization: string | null,
    is_self_owned: boolean | null,
    start_date: string | null,
    end_date: string | null,
    is_current: boolean | null,
    summary: string | null,
    description: string | null,
    skills: [string],
    technologies: [string],
    links: [string],
    images: [{ label: string | null, url: string | null, file_id: string | null }],
    awards_achievements: [ProfileRecord],
    certificates: [ProfileRecord],
    certifications: [ProfileRecord],
    source_document_ids: [string]
  }],

  awards_achievements: [ProfileRecord],
  certificates: [ProfileRecord],
  certifications: [ProfileRecord],
  courses: [ProfileRecord],

  photos: [{
    label: string | null,
    url: string | null,
    file_id: string | null,
    source_document_ids: [string]
  }],

  compensation: [{
    label: "current" | "expected" | string,
    currency: string | null,
    fixed_amount: number | null,
    variable_amount: number | null,
    esops: string | null,
    joining_bonus: number | null,
    start_date: string | null,
    end_date: string | null,
    expected: boolean | null,
    notes: string | null,
    source_document_ids: [string]
  }],

  profile_focus: string | null,
  profile_view: string | null,
  available_views: [string],
  mode_summaries: object,
  source_documents: [{
    document_id: string,
    filename: string,
    document_role: string | null,
    profile_focus: string | null,
    source_quality: number | null,
    signals: [string],
    created_at: string | null
  }],
  auto_updated_at: string | null,
  created_at: Date,
  updated_at: Date
}
```

`ProfileRecord` is reused by awards, achievements, certificates, certifications, and courses:

```js
{
  name: string | null,
  link: string | null,
  issuer: string | null,
  given_by: string | null,
  date: string | null,
  valid_from: string | null,
  valid_until: string | null,
  details: string | null,
  credential_id: string | null,
  record_type: "award_achievement" | "certificate" | "certification" | "course" | string,
  source_document_ids: [string]
}
```

## Supporting Collections

`profile_documents` stores uploaded evidence: original filename, storage path, MIME type, checksum, extracted text, parser metadata, and created date.

`profile_parse_runs` should store each parser attempt: profile id, document id, parser backend, model, prompt version, raw LLM JSON, normalized JSON, validation score, warnings, and timestamps. This keeps the final `profiles` document clean while still making parser decisions auditable.

Recommended indexes:

```js
db.profiles.createIndex({ user_id: 1, updated_at: -1 })
db.profiles.createIndex({ "identity.emails": 1 })
db.profiles.createIndex({ skills: 1 })
db.profile_documents.createIndex({ profile_id: 1, created_at: -1 })
db.profile_parse_runs.createIndex({ profile_id: 1, document_id: 1, created_at: -1 })
```
