from pydantic import BaseModel, Field, ConfigDict, field_validator


class CustomerFeatures(BaseModel):
	model_config= ConfigDict(extra="forbid")

	genre_bota: str | None
	espece: str | None
	stadededeveloppement: str | None
	hauteurarbre: str | None
	typenature: str | None

	latitude: float | None = Field(ge=-90, le=90)
	longitude: float | None = Field(ge=-180, le=180)

	@field_validator("genre_bota", "espece","stadededeveloppement", "hauteurarbre", "typenature")
	@classmethod
	def validate_text(cls, value):
		if value is not None and not value.strip():
			raise ValueError("Le champ ne peut pas etre vide")
		return value

class PredictionResponse(BaseModel):
	prediction: float
	label:str

class HelpDataRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: CustomerFeatures
    label_correct: int

